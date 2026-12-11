// Mostly adapted from https://gist.github.com/ssylvan/18fb6875824c14aa2b8c
// The MIT License (MIT)
// Copyright © 2023 Sebastian Sylvan
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

use crate::bindings::Log;
use crate::mesh::Mesh;
use glam::{Vec2, Vec3, Vec4};
use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};

/// editor-bake-Vulkan: 이미 섞은 u64 키를 그대로 쓰는 해시(SipHash가 이음매 찾기에서 수 초 걸렸다).
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = v;
    }
}

/// 셀 좌표를 u64 하나로 섞는다(splitmix64 마무리). 다른 셀이 같은 값이 되어도 후보가 늘 뿐이다.
fn mix_cell(x: i32, y: i32, z: i32) -> u64 {
    let mut h = ((x as u32 as u64) | ((y as u32 as u64) << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (z as u32 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    h ^= h >> 31;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 29;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 32)
}

#[derive(Debug, Clone)]
struct Edge {
    a: u32,
    b: u32,
}

impl PartialEq for Edge {
    fn eq(&self, other: &Self) -> bool {
        (self.a == other.a && self.b == other.b) || (self.a == other.b && self.b == other.a)
    }
}

impl Eq for Edge {}

impl Hash for Edge {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let (a, b) = if self.a < self.b {
            (self.a, self.b)
        } else {
            (self.b, self.a)
        };

        a.hash(state);
        b.hash(state);
    }
}

impl Edge {
    #[inline]
    fn new(a: u32, b: u32) -> Self {
        Self { a, b }
    }
}

#[derive(Debug, Clone)]
pub struct Seam {
    edge0_uv0: Vec2,
    edge1_uv0: Vec2,
    edge0_uv1: Vec2,
    edge1_uv1: Vec2,
    group: u32,
}

#[derive(Debug, Clone)]
struct SamplePoint {
    uv_a: Vec2,
    uv_b: Vec2,
    /// Multiplier on the edge constraint, 0 = sample ignored (too much contrast across the seam).
    weight: f32,
}

/// Relative difference across the seam where the constraint starts fading out.
const CONTRAST_FADE_START: f32 = 0.5;
/// Relative difference across the seam where the constraint is fully disabled.
const CONTRAST_FADE_END: f32 = 0.8;

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct Vector2Int {
    x: i32,
    y: i32,
}

impl Vector2Int {
    fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
}

#[inline]
fn vec3_eq_approx(a: Vec3, b: Vec3) -> bool {
    const EPS: f32 = 0.001;
    (a - b).length_squared() < EPS * EPS
}

#[inline]
fn vec2_eq_approx(a: Vec2, b: Vec2) -> bool {
    const EPS: f32 = 0.001;
    (a - b).length_squared() < EPS * EPS
}

// todo seam fixer should probably decode oct normals when testing equality

pub fn find_seams(mesh: &Mesh, flip_uv_y: bool) -> Vec<Seam> {
    let start_time = std::time::Instant::now();

    let verts = &mesh.vertices;

    let is_seam = |e0: &Edge, e1: &Edge| -> u8 {
        let ve0a = mesh.vertices[e0.a as usize];
        let pa0 = ve0a.position;
        let na0 = ve0a.normal_octahedron;
        let uva0 = ve0a.uv;

        let ve1a = mesh.vertices[e1.a as usize];
        let pb0 = ve1a.position;
        let nb0 = ve1a.normal_octahedron;
        let uvb0 = ve1a.uv;

        if ve0a.group() != ve1a.group() || !ve1a.fix_seams() {
            return 0;
        }

        let positions_equal = vec3_eq_approx(pa0, pb0);
        let normals_equal = vec2_eq_approx(na0, nb0);
        let uvs_equal = vec2_eq_approx(uva0, uvb0);

        if positions_equal && normals_equal && !uvs_equal {
            let ve0b = mesh.vertices[e0.b as usize];
            let pa1 = ve0b.position;
            let na1 = ve0b.normal_octahedron;
            let uva1 = ve0b.uv;

            let ve1b = mesh.vertices[e1.b as usize];
            let pb1 = ve1b.position;
            let nb1 = ve1b.normal_octahedron;
            let uvb1 = ve1b.uv;

            let positions_equal = vec3_eq_approx(pa1, pb1);
            let normals_equal = vec2_eq_approx(na1, nb1);
            let uvs_equal = vec2_eq_approx(uva1, uvb1);

            if positions_equal && normals_equal && !uvs_equal {
                return 1;
            }
        }

        let ve1b = mesh.vertices[e1.b as usize];
        let positions_equal = vec3_eq_approx(pa0, ve1b.position);
        let normals_equal = vec2_eq_approx(na0, ve1b.normal_octahedron);
        let uvs_equal = vec2_eq_approx(uva0, ve1b.uv);

        if positions_equal && normals_equal && !uvs_equal {
            let ve0b = mesh.vertices[e0.b as usize];
            let pa1 = ve0b.position;
            let na1 = ve0b.normal_octahedron;
            let uva1 = ve0b.uv;

            let ve1a = mesh.vertices[e1.a as usize];
            let positions_equal = vec3_eq_approx(pa1, ve1a.position);
            let normals_equal = vec2_eq_approx(na1, ve1a.normal_octahedron);
            let uvs_equal = vec2_eq_approx(uva1, ve1a.uv);

            if positions_equal && normals_equal && !uvs_equal {
                return 2;
            }
        }

        0
    };

    // editor-bake-Vulkan: SipHash HashSet 대신 (작은 끝, 큰 끝) 키를 병렬 정렬해 중복을 없앤다.
    // 끝점 순서를 맞추는 것(a < b)은 원래와 같고, 모서리 순서가 매번 같아진다.
    let mut keys: Vec<u64> = mesh
        .indices
        .par_chunks_exact(3)
        .filter(|t| verts[t[0] as usize].fix_seams())
        .flat_map_iter(|t| {
            [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]
                .into_iter()
                .map(|(a, b)| ((a.min(b) as u64) << 32) | a.max(b) as u64)
        })
        .collect();
    keys.par_sort_unstable();
    keys.dedup();
    let edges: Vec<Edge> = keys
        .iter()
        .map(|&k| Edge::new((k >> 32) as u32, k as u32))
        .collect();
    drop(keys);
    Log::msg(&format!("[시간] 이음매 찾기: 모서리 모음 {:.2}s", start_time.elapsed().as_secs_f32()));

    let reference_dir = Vec2::new(1.0, 1.0).normalize_or_zero();

    // A seam requires both endpoints to be position-coincident within EPS, so only edges
    // with an endpoint near e0.a can ever match. Bucket edges by quantised endpoint
    // position and test just those, turning the old all-pairs scan into O(E) expected.
    // Cell size is EPS, so two positions within EPS are never more than one cell apart on
    // any axis and the 3x3x3 neighbourhood is an exact superset of the candidates.
    const CELL: f32 = 0.001;

    let cell_of = |p: Vec3| -> (i32, i32, i32) {
        (
            (p.x / CELL).floor() as i32,
            (p.y / CELL).floor() as i32,
            (p.z / CELL).floor() as i32,
        )
    };

    // editor-bake-Vulkan: 셀마다 Vec를 둔 SipHash HashMap(1,100만 모서리에서 4.6초) 대신
    // (셀 키, 모서리) 쌍을 병렬 정렬하고, 셀 키 → 정렬 배열 구간만 해시맵에 둔다.
    let cell_key = |p: Vec3| -> u64 {
        let (x, y, z) = cell_of(p);
        mix_cell(x, y, z)
    };
    // Index both endpoints: a reversed-orientation match (is_seam == 2) pairs e1.b with e0.a.
    let mut entries: Vec<(u64, u32)> = edges
        .par_iter()
        .enumerate()
        .flat_map_iter(|(index, edge)| {
            [edge.a, edge.b]
                .into_iter()
                .map(move |vertex| (cell_key(verts[vertex as usize].position), index as u32))
        })
        .collect();
    entries.par_sort_unstable();
    let mut grid: HashMap<u64, (u32, u32), BuildHasherDefault<KeyHasher>> =
        HashMap::with_capacity_and_hasher(entries.len() / 2, Default::default());
    let mut start = 0;
    while start < entries.len() {
        let key = entries[start].0;
        let mut end = start + 1;
        while end < entries.len() && entries[end].0 == key {
            end += 1;
        }
        grid.insert(key, (start as u32, end as u32));
        start = end;
    }

    Log::msg(&format!("[시간] 이음매 찾기: 격자 {:.2}s", start_time.elapsed().as_secs_f32()));

    let build_seam = |e0: &Edge, e1: &Edge| -> Seam {
        let ve0a = verts[e0.a as usize];
        let ve0b = verts[e0.b as usize];
        let mut edge0_uv0 = ve0a.uv;
        let mut edge0_uv1 = ve0b.uv;
        let edge0_p0 = ve0a.position;
        let edge0_p1 = ve0b.position;

        let ve1a = verts[e1.a as usize];
        let ve1b = verts[e1.b as usize];
        let mut edge1_uv0 = ve1a.uv;
        let mut edge1_uv1 = ve1b.uv;
        let edge1_p0 = ve1a.position;
        let edge1_p1 = ve1b.position;

        if flip_uv_y {
            edge0_uv0.y = 1.0 - edge0_uv0.y;
            edge0_uv1.y = 1.0 - edge0_uv1.y;

            edge1_uv0.y = 1.0 - edge1_uv0.y;
            edge1_uv1.y = 1.0 - edge1_uv1.y;
        }

        let seam_dir = (edge0_uv0 - edge1_uv0).normalize_or_zero();
        if seam_dir.dot(reference_dir) < 0.0 {
            std::mem::swap(&mut edge0_uv0, &mut edge1_uv0);
            std::mem::swap(&mut edge0_uv1, &mut edge1_uv1);
        }

        debug_assert!(vec3_eq_approx(edge0_p0, edge1_p0));
        debug_assert!(vec3_eq_approx(edge0_p1, edge1_p1));

        // both seams should be confirmed above to be part of the same group already
        let group = ve0a.group();

        Seam {
            edge0_uv0,
            edge0_uv1,
            edge1_uv0,
            edge1_uv1,
            group,
        }
    };

    let seams: Vec<Seam> = (0..edges.len())
        .into_par_iter()
        .map(|i| {
            let e0 = &edges[i];
            let ve0a = verts[e0.a as usize];
            let (cx, cy, cz) = cell_of(ve0a.position);

            let mut candidates = Vec::new();
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(&(s, e)) = grid.get(&mix_cell(cx + dx, cy + dy, cz + dz)) {
                            // j > i keeps each unordered pair tested once, as the old scan did.
                            candidates.extend(
                                entries[s as usize..e as usize]
                                    .iter()
                                    .map(|entry| entry.1)
                                    .filter(|&j| j as usize > i),
                            );
                        }
                    }
                }
            }
            // An edge is filed under both endpoints, so it can appear twice per neighbourhood.
            candidates.sort_unstable();
            candidates.dedup();

            let mut local = Vec::new();
            for j in candidates {
                let mut e1 = edges[j as usize].clone();

                let seam = is_seam(e0, &e1);
                if seam != 0 {
                    if seam == 2 {
                        std::mem::swap(&mut e1.a, &mut e1.b);
                    }
                    local.push(build_seam(e0, &e1));
                }
            }
            local
        })
        .flatten()
        .collect();

    let now = std::time::Instant::now();

    let elapsed = now.duration_since(start_time).as_secs_f32();

    Log::msg(&format!(
        "Found {} Seams out of {} Edges in {}s",
        seams.len(),
        edges.len(),
        elapsed
    ));

    seams
}

#[derive(Debug)]
struct PixelInfo {
    position: Vector2Int,
    color: [f32; 4],
}

pub fn fix_seams(
    pixels: &mut [Vec4],
    width: u32,
    height: u32,
    seams: &[Seam],
    debug: bool,
    group: u32,
    channels: usize,
) {
    let mut sample_points = Vec::new();
    let t0 = std::time::Instant::now();

    debug_assert!(channels == 3 || channels == 4);

    let sample_scale = (width * height).isqrt() as f32 * 1.5;

    let edge_constraint_weight = 5.0;
    let tolerance = 0.001;
    let iterations = 100;

    for seam in seams {
        if seam.group != group {
            continue;
        }

        // Use the longer side so a side with higher texel density isn't undersampled.
        let length = f32::max(
            seam.edge0_uv0.distance(seam.edge0_uv1),
            seam.edge1_uv0.distance(seam.edge1_uv1),
        );
        let samples = u32::max(3, (length * sample_scale).ceil() as u32);

        for i in 0..samples {
            let t = i as f32 / (samples - 1) as f32;

            let uv_a = seam.edge0_uv0.lerp(seam.edge0_uv1, t);
            let uv_b = seam.edge1_uv0.lerp(seam.edge1_uv1, t);

            sample_points.push(SamplePoint {
                uv_a,
                uv_b,
                weight: 1.0,
            });
        }
    }

    if sample_points.len() == 0 {
        return;
    }

    let mut pixel_info: Vec<PixelInfo> = Vec::new();
    // editor-bake-Vulkan: 픽셀 → 번호를 SipHash HashMap 대신 그림 크기 배열로(없음 = u32::MAX).
    let mut pixel_map: Vec<u32> = vec![u32::MAX; (width * height) as usize];

    let size = Vec2::new(width as f32, height as f32);
    let (w, h) = (width as i32, height as i32);

    for point in &sample_points {
        for (side, uv) in [point.uv_a, point.uv_b].into_iter().enumerate() {
            let (taps, _) = bilinear_taps(uv * size - Vec2::new(0.5, 0.5), w, h);

            for (x, y) in taps {
                let key = Vector2Int::new(x, y);
                let index = (y * w + x) as usize;
                if pixel_map[index] != u32::MAX {
                    continue;
                }

                let color = pixels[index];

                if debug {
                    // side 0 = red, side 1 = green
                    pixels[index].x = if side == 0 { 1.0 } else { 0.0 };
                    pixels[index].y = if side == 0 { 0.0 } else { 1.0 };
                    pixels[index].z = 0.0;
                }

                pixel_map[index] = pixel_info.len() as u32;
                pixel_info.push(PixelInfo {
                    position: key,
                    color: [color.x, color.y, color.z, color.w],
                });
            }
        }
    }

    let msg = format!(
        "Created {} sample points for {} seams",
        sample_points.len(),
        seams.len()
    );
    Log::msg(&msg);

    if debug {
        return;
    }

    // Per pixel [min, max] of the original colors it is tied to through a constraint. The
    // unconstrained least squares solve can overshoot (ringing, negative values) when the two
    // sides differ a lot, which shows up as dark/odd blotches; clamping to this range stops it.
    let mut range_min: Vec<[f32; 4]> = pixel_info.iter().map(|p| p.color).collect();
    let mut range_max: Vec<[f32; 4]> = range_min.clone();

    let mut skipped = 0usize;
    for point in sample_points.iter_mut() {
        let (taps_a, w_a) = bilinear_taps(point.uv_a * size - Vec2::new(0.5, 0.5), w, h);
        let (taps_b, w_b) = bilinear_taps(point.uv_b * size - Vec2::new(0.5, 0.5), w, h);
        let ix_a = taps_a.map(|(x, y)| pixel_map[(y * w + x) as usize] as usize);
        let ix_b = taps_b.map(|(x, y)| pixel_map[(y * w + x) as usize] as usize);

        // Contrast across the seam at this sample: relative difference of the bilinear values.
        // Large differences are usually real lighting (e.g. a shadow edge lying on the seam),
        // so fade the constraint out instead of forcing both sides to meet.
        let mut contrast = 0.0f32;
        for c in 0..channels {
            let a: f32 = (0..4).map(|k| pixel_info[ix_a[k]].color[c] * w_a[k]).sum();
            let b: f32 = (0..4).map(|k| pixel_info[ix_b[k]].color[c] * w_b[k]).sum();
            let denom = f32::max(a.abs(), b.abs()).max(1e-4);
            contrast = contrast.max((a - b).abs() / denom);
        }

        point.weight = 1.0 - smoothstep(CONTRAST_FADE_START, CONTRAST_FADE_END, contrast);
        if point.weight <= 0.0 {
            skipped += 1;
            continue;
        }

        let mut lo = [f32::MAX; 4];
        let mut hi = [f32::MIN; 4];
        for &i in ix_a.iter().chain(ix_b.iter()) {
            for c in 0..4 {
                lo[c] = lo[c].min(pixel_info[i].color[c]);
                hi[c] = hi[c].max(pixel_info[i].color[c]);
            }
        }
        for &i in ix_a.iter().chain(ix_b.iter()) {
            for c in 0..4 {
                range_min[i][c] = range_min[i][c].min(lo[c]);
                range_max[i][c] = range_max[i][c].max(hi[c]);
            }
        }
    }

    if skipped > 0 {
        Log::msg(&format!(
            "Skipped {} of {} seam samples due to high contrast",
            skipped,
            sample_points.len()
        ));
    }

    let t_contrast = t0.elapsed().as_secs_f32();
    let total_pixels = pixel_info.len();
    let mut at_bs: Vec<VectorX> = (0..channels).map(|_| VectorX::new(total_pixels)).collect();
    let mut guesses: Vec<VectorX> = (0..channels).map(|_| VectorX::new(total_pixels)).collect();

    let at_a = setup_least_squares(
        width,
        height,
        edge_constraint_weight,
        &sample_points,
        &pixel_info,
        &pixel_map,
        &mut at_bs,
        &mut guesses,
    );

    // editor-bake-Vulkan: 채널마다 행렬을 따로 읽던 것을 한 번 읽기로 묶고 행을 병렬로 곱한다.
    // 채널마다 연산 순서는 conjugate_gradient_optimize와 같아 결과도 같다.
    let t_setup = t0.elapsed().as_secs_f32();
    let solutions: Vec<VectorX> = conjugate_gradient_multi(&at_a, &guesses, &at_bs, iterations, tolerance);
    Log::msg(&format!(
        "[시간] 이음매 보정 그룹 {}: 픽셀 {} 표본 {}, 모음·대비 {:.2}s 행렬 {:.2}s 풀기 {:.2}s",
        group, total_pixels, sample_points.len(), t_contrast, t_setup - t_contrast, t0.elapsed().as_secs_f32() - t_setup
    ));

    for (i, pixel) in pixel_info.iter().enumerate() {
        let index = (pixel.position.y * w + pixel.position.x) as usize;
        let solved = |c: usize| solutions[c][i].clamp(range_min[i][c], range_max[i][c]);

        pixels[index].x = solved(0);
        pixels[index].y = solved(1);
        pixels[index].z = solved(2);
        if channels == 4 {
            pixels[index].w = solved(3);
        }
    }
}

/// 4 bilinear taps (clamped to the image, never wrapped) plus their weights.
fn bilinear_taps(sample: Vec2, width: i32, height: i32) -> ([(i32, i32); 4], [f32; 4]) {
    let fx0 = sample.x.floor();
    let fy0 = sample.y.floor();
    let fx = sample.x - fx0;
    let fy = sample.y - fy0;
    let (x0, y0) = (fx0 as i32, fy0 as i32);

    let taps = [(x0, y0), (x0 + 1, y0), (x0 + 1, y0 + 1), (x0, y0 + 1)]
        .map(|(x, y)| (x.clamp(0, width - 1), y.clamp(0, height - 1)));

    let weights = [
        (1.0 - fx) * (1.0 - fy),
        fx * (1.0 - fy),
        fx * fy,
        (1.0 - fx) * fy,
    ];
    (taps, weights)
}

fn bilinear_sample(
    pixel_map: &[u32],
    sample: Vec2,
    width: u32,
    height: u32,
    weight: f32,
    ixs: &mut [usize; 4],
    weights: &mut [f32; 4],
) {
    let (taps, w) = bilinear_taps(sample, width as i32, height as i32);
    for i in 0..4 {
        ixs[i] = pixel_map[(taps[i].1 * width as i32 + taps[i].0) as usize] as usize;
        weights[i] = w[i] * weight;
    }
}

fn setup_least_squares(
    width: u32,
    height: u32,
    edge_constraint_weight: f32,
    sample_points: &[SamplePoint],
    pixel_info: &[PixelInfo],
    pixel_map: &[u32],
    at_bs: &mut [VectorX],
    guesses: &mut [VectorX],
) -> Csr {
    // editor-bake-Vulkan: 원래는 표본마다 64번, 행 안을 선형 탐색해 get/set 했다(큰 그룹 2.4초).
    // 표본 순서대로 (열, 값)을 행별 칸에 모은 뒤 열로 안정 정렬해 더한다. 한 칸에 더하는 순서가
    // 원래(표본 순서, 그 안에서 i·j 순서)와 같아 행렬 값도 같다.
    let n = pixel_info.len();
    let scale = Vec2::new(width as f32, height as f32);
    let half = Vec2::new(0.5, 0.5);
    let mut taps: Vec<([u32; 8], [f32; 8])> = Vec::with_capacity(sample_points.len());
    let (mut si, mut oi) = ([0usize; 4], [0usize; 4]);
    let (mut sw, mut ow) = ([0.0f32; 4], [0.0f32; 4]);
    for point in sample_points {
        if point.weight <= 0.0 {
            continue;
        }
        let weight = edge_constraint_weight * point.weight;
        bilinear_sample(pixel_map, point.uv_a * scale - half, width, height, weight, &mut si, &mut sw);
        bilinear_sample(pixel_map, point.uv_b * scale - half, width, height, weight, &mut oi, &mut ow);
        let mut ix = [0u32; 8];
        let mut wt = [0.0f32; 8];
        for k in 0..4 {
            ix[k] = si[k] as u32;
            ix[k + 4] = oi[k] as u32;
            wt[k] = sw[k];
            wt[k + 4] = ow[k];
        }
        taps.push((ix, wt));
    }

    // 원래 순서: i, j마다 (자기 i, 자기 j) +, (상대 i, 상대 j) +, (자기 i, 상대 j) -, (상대 i, 자기 j) -
    let emit = |ix: &[u32; 8], wt: &[f32; 8], f: &mut dyn FnMut(u32, u32, f32)| {
        for i in 0..4 {
            for j in 0..4 {
                f(ix[i], ix[j], wt[i] * wt[j]);
                f(ix[i + 4], ix[j + 4], wt[i + 4] * wt[j + 4]);
                f(ix[i], ix[j + 4], -(wt[i] * wt[j + 4]));
                f(ix[i + 4], ix[j], -(wt[i + 4] * wt[j]));
            }
        }
    };
    let mut start = vec![0u32; n + 1];
    for (ix, wt) in &taps {
        emit(ix, wt, &mut |r, _, _| start[r as usize + 1] += 1);
    }
    for r in 0..n {
        start[r + 1] += start[r];
    }
    let total = start[n] as usize;
    let mut cols = vec![0u32; total];
    let mut vals = vec![0.0f32; total];
    let mut fill: Vec<u32> = start[..n].to_vec();
    for (ix, wt) in &taps {
        emit(ix, wt, &mut |r, c, v| {
            let at = fill[r as usize] as usize;
            cols[at] = c;
            vals[at] = v;
            fill[r as usize] += 1;
        });
    }
    drop(taps);
    drop(fill);

    let rows: Vec<(Vec<u32>, Vec<f32>)> = (0..n)
        .into_par_iter()
        .map(|r| {
            let (s, e) = (start[r] as usize, start[r + 1] as usize);
            let mut order: Vec<u32> = (s as u32..e as u32).collect();
            order.sort_by_key(|&k| cols[k as usize]); // 안정 정렬: 같은 열은 넣은 순서
            let mut indices: Vec<u32> = Vec::with_capacity(order.len() + 1);
            let mut coefficients: Vec<f32> = Vec::with_capacity(order.len() + 1);
            for &k in &order {
                let (col, val) = (cols[k as usize], vals[k as usize]);
                if indices.last() == Some(&col) {
                    *coefficients.last_mut().unwrap() += val;
                } else {
                    indices.push(col);
                    coefficients.push(0.0 + val);
                }
            }
            // 원래처럼 모든 제약을 더한 뒤 대각에 1을 더한다(없으면 새로 넣음)
            match indices.binary_search(&(r as u32)) {
                Ok(d) => coefficients[d] += 1.0,
                Err(d) => {
                    indices.insert(d, r as u32);
                    coefficients.insert(d, 1.0);
                }
            }
            (indices, coefficients)
        })
        .collect();
    drop(cols);
    drop(vals);
    let nnz: usize = rows.iter().map(|row| row.0.len()).sum();
    let mut a = Csr {
        start: Vec::with_capacity(n + 1),
        cols: Vec::with_capacity(nnz),
        vals: Vec::with_capacity(nnz),
    };
    a.start.push(0);
    for (indices, coefficients) in rows {
        a.cols.extend_from_slice(&indices);
        a.vals.extend_from_slice(&coefficients);
        a.start.push(a.cols.len() as u32);
    }

    for (i, pixel) in pixel_info.iter().enumerate() {
        for c in 0..at_bs.len() {
            at_bs[c][i] = pixel.color[c];
            guesses[c][i] = pixel.color[c];
        }
    }
    a
}

/// editor-bake-Vulkan: 연속 배열 희소 행렬(CSR). 행마다 Vec를 두던 SparseMat보다 곱셈의 메모리 읽기가 적다.
struct Csr {
    start: Vec<u32>,
    cols: Vec<u32>,
    vals: Vec<f32>,
}

/// 여러 채널(같은 행렬 A, 다른 b)을 한 번에 푸는 켤레 기울기법. 채널마다의 계산 단계는
/// conjugate_gradient_optimize와 같고, 행렬 곱·내적·갱신을 병렬로 한다.
fn conjugate_gradient_multi(
    a: &Csr,
    guesses: &[VectorX],
    bs: &[VectorX],
    num_iterations: usize,
    tolerance: f32,
) -> Vec<VectorX> {
    let c = bs.len();
    let n = a.start.len() - 1;
    let mut x = vec![0.0f32; n * c];
    for ch in 0..c {
        for i in 0..n {
            x[i * c + ch] = guesses[ch][i];
        }
    }
    let mut ap = vec![0.0f32; n * c];
    const ROWS: usize = 1024;
    let mul = |out: &mut [f32], v: &[f32]| {
        out.par_chunks_mut(ROWS * c).enumerate().for_each(|(chunk, oc)| {
            for (local, o) in oc.chunks_exact_mut(c).enumerate() {
                let row = chunk * ROWS + local;
                let mut sum = [0.0f32; 4];
                for k in a.start[row] as usize..a.start[row + 1] as usize {
                    let j = a.cols[k] as usize;
                    let coef = a.vals[k];
                    for ch in 0..c {
                        sum[ch] += v[j * c + ch] * coef;
                    }
                }
                o.copy_from_slice(&sum[..c]);
            }
        });
    };
    // editor-bake-Vulkan: 내적·갱신도 병렬로(원래 채널마다 직렬로 5번 훑어 큰 그룹에서 풀기 5.8초).
    // 내적은 고정 크기 조각마다 더한 뒤 조각 순서대로 합쳐 실행마다 같은 값을 낸다(직렬 합과는 반올림만 다름).
    const CHUNK: usize = 8192;
    let dots = |u: &[f32], v: &[f32]| -> [f32; 4] {
        let partial: Vec<[f32; 4]> = u
            .par_chunks(CHUNK * c)
            .zip(v.par_chunks(CHUNK * c))
            .map(|(uc, vc)| {
                let mut sum = [0.0f32; 4];
                for (uu, vv) in uc.chunks_exact(c).zip(vc.chunks_exact(c)) {
                    for ch in 0..c {
                        sum[ch] += uu[ch] * vv[ch];
                    }
                }
                sum
            })
            .collect();
        let mut sum = [0.0f32; 4];
        for part in partial {
            for ch in 0..c {
                sum[ch] += part[ch];
            }
        }
        sum
    };
    mul(&mut ap, &x);
    let mut r = vec![0.0f32; n * c];
    for i in 0..n {
        for ch in 0..c {
            r[i * c + ch] = bs[ch][i] - ap[i * c + ch];
        }
    }
    let mut p = r.clone();
    let mut rsq = dots(&r, &r);
    let mut active = [false; 4];
    for ch in 0..c {
        active[ch] = rsq[ch] != 0.0;
    }
    let limit = tolerance * tolerance * n as f32;

    let mut iterations_done = 0;
    for _ in 0..num_iterations {
        if !active.iter().any(|&v| v) {
            break;
        }
        iterations_done += 1;
        mul(&mut ap, &p);
        let denom = dots(&p, &ap);
        let mut alpha = [0.0f32; 4];
        let mut step = [false; 4];
        for ch in 0..c {
            if !active[ch] {
                continue;
            }
            if denom[ch].abs() < 1e-20 {
                active[ch] = false;
                continue;
            }
            alpha[ch] = rsq[ch] / denom[ch];
            step[ch] = true;
        }
        x.par_chunks_mut(CHUNK * c)
            .zip(r.par_chunks_mut(CHUNK * c))
            .zip(p.par_chunks(CHUNK * c).zip(ap.par_chunks(CHUNK * c)))
            .for_each(|((xc, rc), (pc, ac))| {
                for i in 0..xc.len() / c {
                    for ch in 0..c {
                        if step[ch] {
                            xc[i * c + ch] += pc[i * c + ch] * alpha[ch];
                            rc[i * c + ch] += ac[i * c + ch] * -alpha[ch];
                        }
                    }
                }
            });
        let rsq_new = dots(&r, &r);
        let mut beta = [0.0f32; 4];
        let mut update = [false; 4];
        for ch in 0..c {
            if !step[ch] {
                continue;
            }
            if rsq_new[ch] < limit {
                active[ch] = false;
                continue;
            }
            beta[ch] = rsq_new[ch] / rsq[ch];
            update[ch] = true;
            rsq[ch] = rsq_new[ch];
        }
        p.par_chunks_mut(CHUNK * c)
            .zip(r.par_chunks(CHUNK * c))
            .for_each(|(pc, rc)| {
                for i in 0..pc.len() / c {
                    for ch in 0..c {
                        if update[ch] {
                            pc[i * c + ch] = pc[i * c + ch] * beta[ch] + rc[i * c + ch];
                        }
                    }
                }
            });
    }

    Log::msg(&format!("[시간] 켤레 기울기 반복 {}회(최대 {}), 행 {}", iterations_done, num_iterations, n));
    (0..c)
        .map(|ch| {
            let mut v = VectorX::new(n);
            for i in 0..n {
                v[i] = x[i * c + ch];
            }
            v
        })
        .collect()
}

#[allow(dead_code)]
fn conjugate_gradient_optimize(
    a: &SparseMat,
    guess: &VectorX,
    b: &VectorX,
    num_iterations: usize,
    tolerance: f32,
) -> VectorX {
    let n = guess.size();

    let mut p = VectorX::new(n);
    let mut r = VectorX::new(n);
    let mut ap = VectorX::new(n);
    let mut tmp = VectorX::new(n);
    let mut x = VectorX::new(n);

    x.copy_from(guess);

    SparseMat::mul(&mut tmp, a, &x);
    VectorX::sub(&mut r, b, &tmp);

    p.copy_from(&r);
    let mut rsq = VectorX::dot(&r, &r);
    if rsq == 0.0 {
        return x;
    }

    for _ in 0..num_iterations {
        SparseMat::mul(&mut ap, a, &p);

        let denom = VectorX::dot(&p, &ap);
        if denom.abs() < 1e-20 {
            break;
        }
        let alpha = rsq / denom;

        x.add_scaled(&p, alpha);
        r.add_scaled(&ap, -alpha);

        let rsq_new = VectorX::dot(&r, &r);

        if rsq_new < tolerance * tolerance * n as f32 {
            break;
        }

        let beta = rsq_new / rsq;
        p.mul_add_assign(beta, &r);
        rsq = rsq_new;
    }

    x
}

#[derive(Clone, Default)]
pub struct Row {
    pub size: usize,
    pub capacity: usize,
    pub coefficients: Vec<f32>,
    pub indices: Vec<usize>,
}

impl Row {
    pub fn new() -> Self {
        Self::default()
    }

    // pub fn get(&mut self, column: usize) -> f32 {
    //     let index = self.get_column_index_and_grow_if_needed(column);
    //     self.coefficients[index]
    // }

    pub fn get(&self, column: usize) -> f32 {
        for i in 0..self.size {
            if self.indices[i] == column {
                return self.coefficients[i];
            }
        }

        0.0
    }

    pub fn set(&mut self, column: usize, value: f32) {
        let index = self.get_column_index_and_grow_if_needed(column);
        self.coefficients[index] = value;
    }

    fn grow(&mut self) {
        self.capacity = if self.capacity == 0 {
            16
        } else {
            self.capacity + self.capacity / 2
        };
        self.coefficients.resize(self.capacity, 0.0);
        self.indices.resize(self.capacity, 0);
    }

    fn find_closest_index(&self, column_index: usize) -> usize {
        for i in 0..self.size {
            if self.indices[i] >= column_index {
                return i;
            }
        }
        self.size
    }

    fn get_column_index_and_grow_if_needed(&mut self, column: usize) -> usize {
        let index = self.find_closest_index(column);

        if self.size == 0 || index >= self.size || self.indices[index] != column {
            if self.size == self.capacity {
                self.grow();
            }

            let mut prev_coeff = 0.0;
            let mut prev_index = column;
            self.size += 1;

            for i in index..self.size {
                let tmp_coeff = self.coefficients[i];
                let tmp_index = self.indices[i];
                self.coefficients[i] = prev_coeff;
                self.indices[i] = prev_index;
                prev_coeff = tmp_coeff;
                prev_index = tmp_index;
            }
        }
        index
    }
}

pub struct SparseMat {
    pub rows: Vec<Row>,
    pub num_rows: usize,
    // pub num_cols: usize,
}

#[allow(dead_code)] // editor-bake-Vulkan: 이음매 보정은 Csr을 쓰고 conjugate_gradient_optimize(안 씀)만 쓴다
impl SparseMat {
    pub fn new(num_rows: usize, _num_cols: usize) -> Self {
        let rows = vec![Row::new(); num_rows];
        SparseMat {
            rows,
            num_rows,
            // num_cols,
        }
    }

    pub fn get(&mut self, row: usize, column: usize) -> f32 {
        self.rows[row].get(column)
    }

    pub fn set(&mut self, row: usize, column: usize, value: f32) {
        self.rows[row].set(column, value);
    }

    pub fn mul(out_vector: &mut VectorX, a: &SparseMat, x: &VectorX) {
        for r in 0..a.num_rows {
            out_vector[r] = Self::dot(x, &a.rows[r]);
        }
    }

    fn dot(x: &VectorX, row: &Row) -> f32 {
        let mut sum = 0.0;
        for i in 0..row.size {
            sum += x[row.indices[i]] * row.coefficients[i];
        }
        sum
    }
}

pub struct VectorX {
    pub data: Vec<f32>,
}

impl VectorX {
    pub fn new(size: usize) -> Self {
        VectorX {
            data: vec![0.0; size],
        }
    }

    pub fn size(&self) -> usize {
        self.data.len()
    }

    pub fn copy_from(&mut self, other: &VectorX) {
        self.data.clone_from_slice(&other.data);
    }

    pub fn sub(result: &mut VectorX, a: &VectorX, b: &VectorX) {
        for i in 0..a.size() {
            result[i] = a[i] - b[i];
        }
    }

    pub fn dot(a: &VectorX, b: &VectorX) -> f32 {
        let mut sum = 0.0;
        for i in 0..a.size() {
            sum += a[i] * b[i];
        }
        sum
    }

    pub fn add_scaled(&mut self, other: &VectorX, scale: f32) {
        for i in 0..self.size() {
            self.data[i] += other.data[i] * scale;
        }
    }

    pub fn mul_add_assign(&mut self, scale: f32, other: &VectorX) {
        for i in 0..self.size() {
            self.data[i] = self.data[i] * scale + other.data[i];
        }
    }
}

impl std::ops::Index<usize> for VectorX {
    type Output = f32;
    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}

impl std::ops::IndexMut<usize> for VectorX {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.data[index]
    }
}
