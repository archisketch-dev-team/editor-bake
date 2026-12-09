//! glim-bake: GLIM을 Unity 없이, 창 없이 실행해 라이트맵 EXR을 만든다.
//!
//! 사용: glim-bake <scene_dir> <out_dir>
//! 입력 형식은 docs/scene-format.md 참고 (scene.json + meshes.bin + 선택 파일).
//! 출력: out_dir/Lightmap-<그룹 번호>_Diffuse.exr, out_dir/timing.json

use glam::{Vec2, Vec3};
use glim::bindings::*;
use glim::lights::{Light, LightType};
use glim::mesh::FfiMesh;
use glim::texture2d::encode_r11g11b10;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static T0: OnceLock<Instant> = OnceLock::new();
static LOG: Mutex<Vec<(f64, String)>> = Mutex::new(Vec::new());
static LAST_PROGRESS: AtomicI32 = AtomicI32::new(-1);

fn now() -> f64 {
    T0.get().map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0)
}

extern "C" fn logger(data: Log) {
    let t = now();
    match data.ty {
        LogType::Progress => {
            // 10 % 단위로만 찍는다 (살아 있는지 확인용)
            let step = (data.progress * 10.0).floor() as i32;
            if LAST_PROGRESS.swap(step, Ordering::Relaxed) != step {
                println!("[{t:9.2}] progress {:.0}%", data.progress * 100.0);
            }
        }
        LogType::Info => {
            let m = data.message.to_string();
            println!("[{t:9.2}] {m}");
            LOG.lock().unwrap().push((t, m));
        }
        LogType::Error => {
            let m = data.message.to_string();
            eprintln!("[{t:9.2}] ERROR {m}");
            LOG.lock().unwrap().push((t, format!("ERROR {m}")));
        }
    }
}

extern "C" fn probes_callback(_data: LightprobesReadbackData) {}

#[derive(Deserialize)]
struct Scene {
    #[serde(default)]
    config: Cfg,
    #[serde(default)]
    sky: Sky,
    groups: Vec<Group>,
    #[serde(default = "default_bin")]
    bin: String,
    meshes: Vec<MeshRef>,
    #[serde(default)]
    lights: Vec<LightDef>,
    #[serde(default)]
    alphas: Vec<AlphaDef>,
}

fn default_bin() -> String {
    "meshes.bin".into()
}
fn yes() -> bool {
    true
}
fn white() -> [u8; 4] {
    [255, 255, 255, 255]
}
fn neg_z() -> [f32; 3] {
    [0.0, 0.0, -1.0]
}
fn y_up() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}
fn half() -> f32 {
    0.5
}

#[derive(Deserialize)]
#[serde(default)]
struct Cfg {
    hardware_rt: bool,
    light_tree: bool,
    direct_light_samples: u32,
    direct_emission_samples: u32,
    indirect_samples: u32,
    bounce_count: u32,
    skybox_intensity: f32,
    indirect_intensity: f32,
    emissive_multiplier: f32,
    ao_intensity: f32,
    ao_range: f32,
    coverage_max_samples: u32,
    coverage_min_threshold: f32,
    antialiasing: bool,
    leak_detection: bool,
    /// 간접광 표본 한도(Cycles sample_clamp_indirect), 0 = 자르지 않음
    indirect_clamp: f32,
    /// "inverse_square" | "unity"
    light_falloff: String,
    validation: bool,
    device_index: i32,
    seams_debug: bool,
}

impl Default for Cfg {
    fn default() -> Self {
        Cfg {
            hardware_rt: true,
            light_tree: true,
            direct_light_samples: 256,
            direct_emission_samples: 512,
            indirect_samples: 256,
            bounce_count: 1,
            skybox_intensity: 1.0,
            indirect_intensity: 1.0,
            emissive_multiplier: 1.0,
            ao_intensity: 0.0,
            ao_range: 1.0,
            coverage_max_samples: 4,
            coverage_min_threshold: 0.1,
            antialiasing: true,
            leak_detection: true,
            indirect_clamp: 0.0,
            light_falloff: "inverse_square".into(),
            validation: false,
            device_index: -1,
            seams_debug: false,
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Sky {
    /// 단색 하늘 (cubemap 파일이 없을 때)
    color: [f32; 3],
    /// RGBA f32 6면 큐브맵 원시 파일 (면 순서 +X -X +Y -Y +Z -Z)
    cubemap: Option<String>,
    size: u32,
}

#[derive(Deserialize)]
struct Group {
    name: String,
    res: u32,
    /// RGBA8 원시 파일 (res*res*4), 없으면 albedo_color로 채운다
    #[serde(default)]
    albedo: Option<String>,
    #[serde(default = "white")]
    albedo_color: [u8; 4],
    /// RGB f32 원시 파일 (res*res*3), 없으면 0
    #[serde(default)]
    emission: Option<String>,
    #[serde(default)]
    denoise: bool,
    #[serde(default = "yes")]
    dilate: bool,
    #[serde(default)]
    fix_seams: bool,
    #[serde(default)]
    discard: bool,
}

#[derive(Deserialize)]
struct MeshRef {
    #[serde(default)]
    name: String,
    /// meshes.bin 안의 바이트 위치
    offset: u64,
    vertices: u32,
    indices: u32,
    group: u32,
    /// true면 위치·노멀·UV2 뒤에 UV0(f32*2)가 있다
    #[serde(default)]
    has_uv0: bool,
    #[serde(default)]
    transparent: bool,
    #[serde(default)]
    no_shadows: bool,
    #[serde(default)]
    backface_gi: bool,
    /// 뒷면 텍셀도 굽는다(Lightmap-<번호>_Back.exr). 뒷면 GI는 켜지 않는다
    #[serde(default)]
    two_sided: bool,
    #[serde(default)]
    emissive: bool,
    #[serde(default)]
    emission_multiplier: f32,
    #[serde(default = "yes")]
    fix_seams: bool,
    #[serde(default)]
    transmission: f32,
    #[serde(default = "half")]
    cutoff: f32,
    /// alphas 번호 (-1: 알파 텍스처 없음)
    #[serde(default = "minus_one")]
    alpha_index: i32,
    #[serde(default)]
    alpha_blend: bool,
    #[serde(default = "one")]
    alpha_intensity: f32,
    #[serde(default = "yes")]
    alpha_wrap: bool,
}

fn minus_one() -> i32 {
    -1
}

fn one() -> f32 {
    1.0
}

/// 알파 텍스처: R8 원시 파일, 0행이 위
#[derive(Deserialize)]
struct AlphaDef {
    file: String,
    w: u32,
    h: u32,
}

#[derive(Deserialize)]
struct LightDef {
    #[serde(rename = "type")]
    ty: String,
    #[serde(default)]
    position: [f32; 3],
    /// 빛이 나가는 방향(조명의 forward). GLIM 규칙으로는 main()에서 바꾼다
    #[serde(default = "neg_z")]
    direction: [f32; 3],
    #[serde(default = "y_up")]
    up: [f32; 3],
    color: [f32; 3],
    #[serde(default)]
    range: f32,
    /// 면·원판: Cycles Light Falloff Smooth(BU²). 세기에 d²/(smooth+d²)를 곱한다. 0이면 끔
    #[serde(default)]
    smooth: f32,
    /// 점·스팟: 그림자 반지름(BU), 방향광: 원반 반각(라디안)
    #[serde(default)]
    shadow_radius_or_angle: f32,
    /// 스팟 바깥 원뿔 전체 각도(도)
    #[serde(default)]
    spot_outer: f32,
    #[serde(default)]
    spot_inner_percent: f32,
    /// 면광원: 가로·세로, 원판: 반지름
    #[serde(default)]
    size: [f32; 2],
    #[serde(default = "yes")]
    cast_shadows: bool,
}

fn read_f32(buf: &[u8], off: &mut usize, n: usize) -> Vec<f32> {
    let end = *off + n * 4;
    let v = buf[*off..end]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    *off = end;
    v
}

fn read_u32(buf: &[u8], off: &mut usize, n: usize) -> Vec<u32> {
    let end = *off + n * 4;
    let v = buf[*off..end]
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    *off = end;
    v
}

/// 노멀맵을 쓰지 않으므로 노멀에 수직인 아무 단위 벡터면 된다
fn tangent_for(n: Vec3) -> [f32; 4] {
    let a = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let t = n.cross(a).normalize_or_zero();
    [t.x, t.y, t.z, 1.0]
}

fn main() {
    T0.set(Instant::now()).ok();
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("사용: glim-bake <scene_dir> <out_dir>");
        std::process::exit(1);
    }
    let scene_dir = PathBuf::from(&args[1]);
    let out_dir = PathBuf::from(&args[2]);
    std::fs::create_dir_all(&out_dir).expect("out_dir 생성 실패");

    let scene: Scene = serde_json::from_str(
        &std::fs::read_to_string(scene_dir.join("scene.json")).expect("scene.json 읽기 실패"),
    )
    .expect("scene.json 해석 실패");
    let bin = std::fs::read(scene_dir.join(&scene.bin)).expect("meshes.bin 읽기 실패");
    let t_read = now();

    let c = &scene.config;
    let config = GlimConfig {
        coordinate_system: CoordinateSystem::Default,
        is_preview: false,
        vulkan_validation_layers: c.validation,
        seams_debug: c.seams_debug,
        hardware_rt: c.hardware_rt,
        throttle_preview_ms: 0,
        vulkan_device_index: c.device_index,
        preview_settings: LightmapSettings {
            width: 64,
            height: 64,
            denoise: false,
            dilate: false,
            fix_seams: false,
            discard: false,
        },
        camera_position: Vec3::ZERO,
        camera_forward: Vec3::NEG_Z,
        log_callback: logger,
        lightprobes_read_callback: probes_callback,
        probe_samples: 0,
        light_falloff: if c.light_falloff == "unity" {
            LightFalloffType::UnityBuiltIn
        } else {
            LightFalloffType::InverseSquare
        },
        light_tree: c.light_tree,
        direct_light_samples: c.direct_light_samples,
        direct_emission_samples: c.direct_emission_samples,
        indirect_samples: c.indirect_samples,
        bounce_count: c.bounce_count,
        lightmap_mode: LightmapMode::NonDirectional,
        skybox_intensity: c.skybox_intensity,
        indirect_intensity: c.indirect_intensity,
        lightprobe_deringing: 0.0,
        emissive_multiplier: c.emissive_multiplier,
        ao_intensity: c.ao_intensity,
        ao_range: c.ao_range,
        coverage_max_samples: c.coverage_max_samples,
        coverage_min_threshold: c.coverage_min_threshold,
        antialiasing: c.antialiasing,
        leak_detection: c.leak_detection,
        indirect_clamp: c.indirect_clamp,
    };

    // GLIM은 FfiString을 바로 String으로 복사하지만, 호출이 끝날 때까지 살아 있게 둔다
    let out_str = out_dir.to_string_lossy().to_string();
    let app = app_new(config, FfiString::new(&out_str));
    if app.is_null() {
        eprintln!("app_new 실패 (Vulkan 장치를 못 열었을 수 있음)");
        std::process::exit(2);
    }
    let t_init = now();

    // 라이트맵 그룹: 알베도(RGBA8), 발광(r11g11b10)
    for g in &scene.groups {
        let n = (g.res * g.res) as usize;
        let albedo = match &g.albedo {
            Some(f) => {
                let v = std::fs::read(scene_dir.join(f)).expect("albedo 읽기 실패");
                assert_eq!(v.len(), n * 4, "albedo 크기가 res*res*4가 아님: {f}");
                v
            }
            None => g.albedo_color.repeat(n),
        };
        let emission: Vec<u8> = match &g.emission {
            Some(f) => {
                let v = std::fs::read(scene_dir.join(f)).expect("emission 읽기 실패");
                assert_eq!(v.len(), n * 12, "emission 크기가 res*res*3*4가 아님: {f}");
                v.chunks_exact(12)
                    .flat_map(|b| {
                        let r = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        let gg = f32::from_le_bytes([b[4], b[5], b[6], b[7]]);
                        let bb = f32::from_le_bytes([b[8], b[9], b[10], b[11]]);
                        encode_r11g11b10(r, gg, bb)
                    })
                    .collect()
            }
            None => vec![0u8; n * 4],
        };
        let settings = LightmapSettings {
            width: g.res,
            height: g.res,
            denoise: g.denoise,
            dilate: g.dilate,
            fix_seams: g.fix_seams,
            discard: g.discard,
        };
        app_add_lightmap_group(
            app,
            settings,
            albedo.as_ptr(),
            albedo.len() as u32,
            emission.as_ptr(),
            emission.len() as u32,
            FfiString::new(&g.name),
            FfiString::new(""),
            FfiString::new(""),
        );
    }

    // 알파 텍스처 (scene.json alphas 순서가 메시 alpha_index)
    for a in &scene.alphas {
        let px = std::fs::read(scene_dir.join(&a.file)).unwrap_or_else(|e| panic!("{}: {e}", a.file));
        assert_eq!(px.len(), (a.w * a.h) as usize, "알파 크기가 w*h가 아님: {}", a.file);
        app_add_alpha_texture(app, px.as_ptr(), px.len() as u32, a.w, a.h);
    }

    // 메시: 위치 f32*3, 노멀 f32*3, UV2 f32*2, [UV0 f32*2], 인덱스 u32
    let (mut n_vert, mut n_tri) = (0u64, 0u64);
    for m in &scene.meshes {
        let nv = m.vertices as usize;
        let mut off = m.offset as usize;
        let pos = read_f32(&bin, &mut off, nv * 3);
        let nrm = read_f32(&bin, &mut off, nv * 3);
        let uv2 = read_f32(&bin, &mut off, nv * 2);
        let uv0 = if m.has_uv0 {
            read_f32(&bin, &mut off, nv * 2)
        } else {
            uv2.clone()
        };
        let idx = read_u32(&bin, &mut off, m.indices as usize);
        let vertices: Vec<Vec3> = pos.chunks_exact(3).map(|p| Vec3::new(p[0], p[1], p[2])).collect();
        let normals: Vec<Vec3> = nrm.chunks_exact(3).map(|p| Vec3::new(p[0], p[1], p[2])).collect();
        // 장면 파일은 Blender UV(아래가 v=0). GLIM은 위가 v=0이라 뒤집어 넘긴다 → EXR이 Blender와 같은 방향
        let lm_uvs: Vec<Vec2> = uv2.chunks_exact(2).map(|p| Vec2::new(p[0], 1.0 - p[1])).collect();
        let main_uvs: Vec<Vec2> = uv0.chunks_exact(2).map(|p| Vec2::new(p[0], 1.0 - p[1])).collect();
        let tangents: Vec<[f32; 4]> = normals.iter().map(|&n| tangent_for(n)).collect();
        assert!(
            (m.group as usize) < scene.groups.len(),
            "mesh {} group {} 없음",
            m.name,
            m.group
        );
        let mesh = FfiMesh {
            vertices: vertices.as_ptr(),
            normals: normals.as_ptr(),
            lightmap_uvs: lm_uvs.as_ptr(),
            main_uvs: main_uvs.as_ptr(),
            tangents: tangents.as_ptr(),
            indices: idx.as_ptr(),
            vertices_length: nv as u32,
            indices_length: m.indices,
            lightmap_group: m.group,
            backface_gi: m.backface_gi,
            emissive: m.emissive,
            fix_seams: m.fix_seams,
            transparent: m.transparent,
            no_shadows: m.no_shadows,
            alpha_index: m.alpha_index,
            alpha_wrap: m.alpha_wrap,
            cutoff: m.cutoff,
            alpha_blend: m.alpha_blend,
            alpha_intensity: m.alpha_intensity,
            transmission: m.transmission,
            emission_multiplier: m.emission_multiplier,
            shadow_terminator: true,
            two_sided_texels: m.two_sided,
        };
        app_add_mesh(app, mesh);
        n_vert += nv as u64;
        n_tri += (m.indices / 3) as u64;
    }

    for l in &scene.lights {
        let ty = match l.ty.as_str() {
            "directional" | "sun" => LightType::Directional,
            "point" => LightType::Point,
            "spot" => LightType::Spot,
            "area" => LightType::Area,
            "disc" => LightType::Disc,
            other => panic!("모르는 조명 종류: {other}"),
        };
        // GLIM(app_add_light)은 방향 부호를 뒤집는다. Unity 연결 코드와 같게 넘긴다:
        // 방향광은 forward, 스팟·면·원판은 -forward (점광원은 쓰지 않음)
        let fwd = Vec3::from(l.direction).normalize();
        let direction = match ty {
            LightType::Spot | LightType::Area | LightType::Disc => -fwd,
            _ => fwd,
        };
        let light = Light {
            position: Vec3::from(l.position),
            ty,
            cast_shadows: l.cast_shadows,
            direction,
            up: Vec3::from(l.up).normalize(),
            range: l.range,
            color: Vec3::from(l.color),
            shadow_radius_or_angle: l.shadow_radius_or_angle,
            spot_inner_percent: l.spot_inner_percent,
            spot_outer: l.spot_outer,
            area_or_cookie_size: Vec2::from(l.size),
            extra: [l.smooth, 0.0, 0.0, 0.0],
            ..Default::default()
        };
        app_add_light(app, light);
    }

    // 하늘: 6면 큐브맵 파일 또는 단색
    let sky_size = scene.sky.size.max(1);
    let sky: Vec<f32> = match &scene.sky.cubemap {
        Some(f) => {
            let v = std::fs::read(scene_dir.join(f)).expect("cubemap 읽기 실패");
            v.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
        }
        None => {
            let s = scene.sky.color;
            [s[0], s[1], s[2], 1.0].repeat((sky_size * sky_size * 6) as usize)
        }
    };
    app_set_skybox(app, sky.as_ptr(), sky.len() as u32, sky_size, sky_size);
    let t_setup = now();
    println!(
        "[{t_setup:9.2}] 입력 준비 끝: 그룹 {} 메시 {} 정점 {} 삼각형 {} 조명 {}",
        scene.groups.len(),
        scene.meshes.len(),
        n_vert,
        n_tri,
        scene.lights.len()
    );

    app_run(app);
    let t_run = now();

    let benchmarks: BTreeMap<String, f32> = {
        let a = unsafe { &*app };
        let mut m = BTreeMap::new();
        for (k, v) in &a.benchmarks {
            *m.entry(k.to_string()).or_insert(0.0) += *v;
        }
        m
    };
    app_destroy(app);
    let t_end = now();

    let log: Vec<serde_json::Value> = LOG
        .lock()
        .unwrap()
        .iter()
        .map(|(t, m)| serde_json::json!([(*t * 1000.0).round() / 1000.0, m]))
        .collect();
    let timing = serde_json::json!({
        "read_s": t_read,
        "vulkan_init_s": t_init - t_read,
        "setup_s": t_setup - t_init,
        "run_s": t_run - t_setup,
        "destroy_s": t_end - t_run,
        "total_s": t_end,
        "glim_benchmarks_s": benchmarks,
        "counts": {"groups": scene.groups.len(), "meshes": scene.meshes.len(), "vertices": n_vert, "triangles": n_tri, "lights": scene.lights.len()},
        "log": log,
    });
    let p: &Path = &out_dir.join("timing.json");
    std::fs::write(p, serde_json::to_string_pretty(&timing).unwrap()).expect("timing.json 쓰기 실패");
    println!("[{t_end:9.2}] 끝: 실행 {:.2}s, 전체 {:.2}s → {}", t_run - t_setup, t_end, out_dir.display());
}
