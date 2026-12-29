use rayon::iter::{IntoParallelRefMutIterator, ParallelIterator};

use core::slice;
use glam::{Vec2, Vec3};
use std::collections::HashMap;
use std::collections::hash_map::Entry;

pub struct Chart {
    pub uvs: Vec<Vec2>,
    base_uvs: Vec<Vec2>,

    pub indices: Vec<u32>,
    pub mesh_id: usize,
    /// Maps this chart's local vertex index -> vertex index in the original input mesh.
    /// Identity when `split_charts` is off.
    pub vertex_map: Vec<u32>,
    pub uv_area: f64,
    pub uv_bounds_area: f64,
    pub bitmap: Bitmap,

    pub chart_uv_min: Vec2,

    // editor-bake: 90도 돌린 배치(rotate 옵션). rot_base_uvs = base_uvs 를 (x, y) -> (y, w - x) 로 돌린 것
    rot_base_uvs: Vec<Vec2>,
    rot_uvs: Vec<Vec2>,
    rot_bitmap: Bitmap,
    pub rotated: bool,

    pub placed_offset: (u32, u32),
    pub final_scale: f32,
    pub world_scale_multiplier: f32,
    user_scale_multiplier: f32,
}

impl Chart {
    fn calculate_area_multiplier(&self, positions: &[Vec3]) -> f32 {
        let mut uv_area = 0.0f64;
        let mut world_area = 0.0f64;

        for chunk in self.indices.chunks_exact(3) {
            let (ia, ib, ic) = (chunk[0] as usize, chunk[1] as usize, chunk[2] as usize);

            let (v1, v2, v3) = (positions[ia], positions[ib], positions[ic]);
            world_area += (v2 - v1).cross(v3 - v1).length() as f64;

            let (u1, u2, u3) = (self.uvs[ia], self.uvs[ib], self.uvs[ic]);
            uv_area += determinant(u1, u2, u3).abs() as f64;
        }

        uv_area *= 0.5;
        world_area *= 0.5;

        if uv_area == 0.0 || world_area == 0.0 {
            return 1.0;
        }

        (world_area.sqrt() / uv_area.sqrt()) as f32
    }

    fn calculate_uv_area(&self) -> f64 {
        let mut area = 0.0f64;

        let scale = self.user_scale_multiplier * self.world_scale_multiplier;

        for chunk in self.indices.chunks_exact(3) {
            let (ia, ib, ic) = (chunk[0] as usize, chunk[1] as usize, chunk[2] as usize);
            area += determinant(
                self.uvs[ia] * scale,
                self.uvs[ib] * scale,
                self.uvs[ic] * scale,
            )
            .abs() as f64;
        }

        area * 0.5
    }

    fn calculate_uv_bounds_area(&self) -> f64 {
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        let scale = self.user_scale_multiplier * self.world_scale_multiplier;

        for uv in &self.uvs {
            let uv = *uv * scale;
            if uv.x < min_x {
                min_x = uv.x;
            }
            if uv.x > max_x {
                max_x = uv.x;
            }
            if uv.y < min_y {
                min_y = uv.y;
            }
            if uv.y > max_y {
                max_y = uv.y;
            }
        }

        let width = (max_x - min_x) as f64;
        let height = (max_y - min_y) as f64;

        (width * height).abs()
    }

    #[cfg(test)]
    pub fn bitmap(&self) -> &Bitmap {
        &self.bitmap
    }

    fn offset_uvs(&mut self) {
        let mut min_x = f32::MAX;
        let mut min_y = f32::MAX;

        for uv in &self.uvs {
            min_x = min_x.min(uv.x);
            min_y = min_y.min(uv.y);
        }

        let offset = Vec2::new(min_x, min_y);
        self.chart_uv_min = offset;
        self.uvs.iter_mut().for_each(|uv| *uv -= offset);
    }

    fn scale_uvs_from_base(&mut self, scale_attempt: f32) {
        let packing_scale =
            scale_attempt * self.user_scale_multiplier * self.world_scale_multiplier;

        self.final_scale = packing_scale;
        let source_uv = &self.base_uvs;
        let scaled_uv = &mut self.uvs;
        for i in 0..source_uv.len() {
            scaled_uv[i] = source_uv[i] * packing_scale;
        }
        if !self.rot_base_uvs.is_empty() {
            self.rot_uvs.resize(self.rot_base_uvs.len(), Vec2::ZERO);
            for i in 0..self.rot_base_uvs.len() {
                self.rot_uvs[i] = self.rot_base_uvs[i] * packing_scale;
            }
        }
    }

    /// editor-bake: 90도 돌린 기준 UV를 만든다 (min 0 기준)
    fn make_rotated(&mut self) {
        let mut w = 0.0_f32;
        for uv in &self.base_uvs {
            w = w.max(uv.x);
        }
        self.rot_base_uvs = self.base_uvs.iter().map(|uv| Vec2::new(uv.y, w - uv.x)).collect();
        self.rot_uvs = self.rot_base_uvs.clone();
    }
}

fn determinant(c: Vec2, c2: Vec2, c3: Vec2) -> f32 {
    let num = c2.y - c3.y;
    let num2 = c.y - c3.y;
    let num3 = c.y - c2.y;
    c.x * num - c2.x * num2 + c3.x * num3
}

// ---------------------------------------------------------------------------
// UV island detection
// ---------------------------------------------------------------------------

fn uf_find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[x as usize];
        parent[x as usize] = parent[p as usize];
        x = parent[x as usize];
    }
    x
}

fn uf_union(parent: &mut [u32], a: u32, b: u32) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        // keep the smaller index as root so results are deterministic
        if ra < rb {
            parent[rb as usize] = ra;
        } else {
            parent[ra as usize] = rb;
        }
    }
}

#[inline]
fn float_key(v: f32) -> u32 {
    // `+ 0.0` turns -0.0 into 0.0 so both hash identically
    (v + 0.0).to_bits()
}

/// Splits a triangle list into UV islands.
///
/// Two triangles belong to the same island if they are connected in UV space:
/// - they share a vertex index, or
/// - they use vertices that sit at the same UV coordinate AND the same 3D position
///   (these are the duplicated vertices Unity creates for hard normals / tangent splits,
///   which are still the same point on the same UV island).
///
/// Vertices that share a UV coordinate but sit at different 3D positions are NOT merged,
/// since that would glue unrelated overlapping islands together.
///
/// Returns one flat triangle-vertex-index list per island (original vertex indices),
/// in order of first appearance.
fn split_into_islands(positions: &[Vec3], uvs: &[Vec2], indices: &[u32]) -> Vec<Vec<u32>> {
    let n = positions.len();
    let mut parent: Vec<u32> = (0..n as u32).collect();

    // weld duplicate vertices (same position + same uv)
    let mut weld: HashMap<[u32; 5], u32> = HashMap::with_capacity(n);
    for i in 0..n {
        let p = positions[i];
        let uv = uvs[i];
        let key = [
            float_key(p.x),
            float_key(p.y),
            float_key(p.z),
            float_key(uv.x),
            float_key(uv.y),
        ];
        match weld.entry(key) {
            Entry::Occupied(e) => uf_union(&mut parent, *e.get(), i as u32),
            Entry::Vacant(e) => {
                e.insert(i as u32);
            }
        }
    }

    // connect vertices through triangles
    for tri in indices.chunks_exact(3) {
        uf_union(&mut parent, tri[0], tri[1]);
        uf_union(&mut parent, tri[1], tri[2]);
    }

    // group triangles by island root
    let mut island_of_root: HashMap<u32, usize> = HashMap::new();
    let mut islands: Vec<Vec<u32>> = Vec::new();

    for tri in indices.chunks_exact(3) {
        let root = uf_find(&mut parent, tri[0]);
        let idx = match island_of_root.get(&root) {
            Some(&idx) => idx,
            None => {
                islands.push(Vec::new());
                let idx = islands.len() - 1;
                island_of_root.insert(root, idx);
                idx
            }
        };
        islands[idx].extend_from_slice(tri);
    }

    islands
}

pub struct UVPacker {
    charts: Vec<Chart>,
    /// mesh_id -> indices into `charts` (several entries when `split_charts` is on)
    pub charts_lookup: Option<HashMap<usize, Vec<usize>>>,
    /// mesh_id -> vertex count of the input mesh
    mesh_vertex_counts: HashMap<usize, usize>,
    width: u32,
    height: u32,
    area: f64,
    brute_force: bool,
    hole_filling: bool,
    split_charts: bool,
    world_scale_exponent: f32,
    pub target: Option<Bitmap>,
    iterations: u32,
    /// editor-bake: 섬을 90도 돌려도 놓아 본다(UVPackmaster rotation_step 90 처럼)
    rotate: bool,
    /// editor-bake: 섬 둘레 여백(픽셀). 0 = GLIM 원래 동작(약 1픽셀)
    margin: u32,
    /// editor-bake: 0 = 한 장. 0보다 크면 가로로 이어 붙인 타일(폭 tile_w 픽셀) 사이 경계 열을 막아 섬이 타일에 걸치지 않게 한다
    tile_w: u32,
    /// editor-bake: 타일 가장자리에서 비워 둘 픽셀 수(tile_w > 0 일 때)
    tile_inset: u32,
}

impl UVPacker {
    pub fn new(
        width: u32,
        height: u32,
        iterations: u32,
        brute_force: bool,
        hole_filling: bool,
        split_charts: bool,
        world_scale_exponent: f32,
    ) -> Self {
        Self {
            charts: Vec::new(),
            charts_lookup: None,
            mesh_vertex_counts: HashMap::new(),
            width,
            height,
            area: width as f64 * height as f64,
            brute_force,
            target: None,
            iterations,
            hole_filling,
            split_charts,
            world_scale_exponent,
            rotate: false,
            margin: 0,
            tile_w: 0,
            tile_inset: 0,
        }
    }

    /// editor-bake: 가로로 이어 붙인 여러 장(UDIM). tile_w 픽셀마다 경계 열을 막는다. 0 = 끔
    pub fn set_tile_width(&mut self, tile_w: u32, inset: u32) {
        self.tile_w = tile_w;
        self.tile_inset = inset;
    }

    /// editor-bake: 회전·여백 옵션
    pub fn set_options(&mut self, rotate: bool, margin: u32) {
        self.rotate = rotate;
        self.margin = margin;
    }

    fn build_chart(
        positions: &[Vec3],
        uvs: &[Vec2],
        indices: Vec<u32>,
        vertex_map: Vec<u32>,
        user_scale_multiplier: f32,
        mesh_id: usize,
        world_scale_exponent: f32,
    ) -> Chart {
        let mut chart = Chart {
            uvs: uvs.to_vec(),
            base_uvs: Vec::new(),
            indices,
            mesh_id,
            vertex_map,
            uv_area: 0.0,
            uv_bounds_area: 0.0,
            bitmap: Bitmap::empty(),
            placed_offset: (0, 0),
            final_scale: 1.0,
            world_scale_multiplier: 1.0,
            user_scale_multiplier: 1.0,
            chart_uv_min: Vec2::ZERO,
            rot_base_uvs: Vec::new(),
            rot_uvs: Vec::new(),
            rot_bitmap: Bitmap::empty(),
            rotated: false,
        };

        chart.offset_uvs();

        chart.user_scale_multiplier = user_scale_multiplier;
        chart.base_uvs = chart.uvs.clone();
        chart.make_rotated();

        let density = chart.calculate_area_multiplier(positions);

        chart.world_scale_multiplier = density.powf(world_scale_exponent);
        chart.uv_area = chart.calculate_uv_area();
        chart.uv_bounds_area = chart.calculate_uv_bounds_area();

        chart
    }

    // todo 2D world scale for meshes where thats possibe (for example a plane)
    /// `split` overrides the packer-wide `split_charts` setting for this mesh:
    /// `Some(false)` keeps the whole mesh as one chart (required for meshes that must use
    /// scale/offset, e.g. GPU instanced materials), `Some(true)` splits it into UV islands,
    /// `None` uses the packer default. Split and non-split meshes can be mixed in one pack.
    pub fn add_mesh(
        &mut self,
        positions: &[Vec3],
        uvs: &[Vec2],
        indices: &[u32],
        user_scale_multiplier: f32,
        mesh_id: usize,
        split: Option<bool>,
    ) {
        if indices.len() % 3 != 0 {
            return;
        }

        if positions.len() != uvs.len() {
            return;
        }

        if indices.iter().any(|&i| i as usize >= positions.len()) {
            return;
        }

        self.mesh_vertex_counts.insert(mesh_id, positions.len());

        if !split.unwrap_or(self.split_charts) {
            // whole mesh = one chart, vertex map is identity
            let vertex_map: Vec<u32> = (0..positions.len() as u32).collect();
            let chart = Self::build_chart(
                positions,
                uvs,
                indices.to_vec(),
                vertex_map,
                user_scale_multiplier,
                mesh_id,
                self.world_scale_exponent,
            );
            self.charts.push(chart);
            return;
        }

        let islands = split_into_islands(positions, uvs, indices);

        // scratch remap table: original vertex -> local vertex of the current island
        let mut remap = vec![u32::MAX; positions.len()];

        for tris in islands {
            let mut vertex_map: Vec<u32> = Vec::new();
            let mut local_indices: Vec<u32> = Vec::with_capacity(tris.len());

            for &v in &tris {
                let slot = &mut remap[v as usize];
                if *slot == u32::MAX {
                    *slot = vertex_map.len() as u32;
                    vertex_map.push(v);
                }
                local_indices.push(*slot);
            }

            let local_positions: Vec<Vec3> =
                vertex_map.iter().map(|&v| positions[v as usize]).collect();
            let local_uvs: Vec<Vec2> = vertex_map.iter().map(|&v| uvs[v as usize]).collect();

            // reset scratch entries for the next island
            for &v in &vertex_map {
                remap[v as usize] = u32::MAX;
            }

            let chart = Self::build_chart(
                &local_positions,
                &local_uvs,
                local_indices,
                vertex_map,
                user_scale_multiplier,
                mesh_id,
                self.world_scale_exponent,
            );
            self.charts.push(chart);
        }
    }

    pub fn pack(&mut self) -> bool {
        self.pack_with_progress(&mut |_, _| false)
    }

    /// `progress(iteration, iteration_count)` is called at the start of every iteration and
    /// returns true to cancel. Returns false if packing failed or was cancelled.
    pub fn pack_with_progress(&mut self, progress: &mut dyn FnMut(u32, u32) -> bool) -> bool {
        if self.charts.is_empty() {
            self.charts_lookup = Some(HashMap::new());
            return true;
        }

        // self.charts.sort_by(|a, b| {
        //     b.uv_area
        //         .partial_cmp(&a.uv_area)
        //         .unwrap_or(std::cmp::Ordering::Equal)
        // });

        // self.charts.sort_by(|a, b| {
        //     b.uv_bounds_area
        //         .partial_cmp(&a.uv_bounds_area)
        //         .unwrap_or(std::cmp::Ordering::Equal)
        // });

        self.charts.sort_by(|a, b| {
            let score_a = a.uv_bounds_area * a.uv_area;
            let score_b = b.uv_bounds_area * b.uv_area;

            score_b
                .partial_cmp(&score_a)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let total_area: f64 = self.charts.iter().map(|x| x.uv_area).sum();
        if total_area == 0.0 {
            return false;
        }

        let maximum_scale = (self.area / total_area).sqrt() as f32;

        let mut low = 0.0_f32;
        let mut high = maximum_scale;
        let mut scale_guess = maximum_scale * 0.75;

        let mut best_scale = 0.0_f32;
        let mut best_placements: Option<(Vec<(u32, u32)>, Vec<bool>)> = None;

        let iterations = self.iterations;
        for iteration in 0..iterations {
            if progress(iteration, iterations) {
                return false;
            }

            if let Some(placements) = self.try_pack_at_scale(scale_guess) {
                if scale_guess > best_scale {
                    best_scale = scale_guess;
                    let rot: Vec<bool> = self.charts.iter().map(|c| c.rotated).collect();
                    best_placements = Some((placements, rot));
                }
                low = scale_guess;
                scale_guess = (scale_guess + high) * 0.5;
            } else {
                high = scale_guess;
                scale_guess = (low + scale_guess) * 0.5;
            }

            if high - low < 1e-4 {
                break;
            }
        }

        let Some((placements, rotations)) = best_placements else {
            return false;
        };

        let inv_w = 1.0 / self.width as f32;
        let inv_h = 1.0 / self.height as f32;

        let margin = self.margin as f32;
        for ((chart, &(ox, oy)), &rot) in self.charts.iter_mut().zip(placements.iter()).zip(rotations.iter()) {
            chart.placed_offset = (ox, oy);
            chart.rotated = rot;

            chart.scale_uvs_from_base(best_scale);
            let bm = Bitmap::rasterize(chart);
            chart.bitmap = bm;

            // final_scale already includes user and world scale multipliers.
            // editor-bake: 여백이 있으면 래스터가 margin 픽셀 안쪽에서 시작한다(rasterize_uvs uv_offset)
            let s = chart.final_scale;
            let src = if rot { &chart.rot_base_uvs } else { &chart.base_uvs };
            for (uv, &base) in chart.uvs.iter_mut().zip(src.iter()) {
                uv.x = (base.x * s + ox as f32 + margin) * inv_w;
                uv.y = (base.y * s + oy as f32 + margin) * inv_h;
            }
        }

        let mut lookup: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, chart) in self.charts.iter().enumerate() {
            lookup.entry(chart.mesh_id).or_default().push(i);
        }
        self.charts_lookup = Some(lookup);

        true
    }

    /// Single scale/offset for a whole mesh. Only meaningful when the mesh ended up as exactly
    /// one chart (always the case when the mesh was added without splitting). With chart splitting use
    /// `get_mesh_uvs` instead; for meshes with several charts this returns identity.
    pub fn get_scale_offset(&self, mesh_id: usize) -> (Vec2, Vec2) {
        let Some(lookup) = &self.charts_lookup else {
            return (Vec2::ONE, Vec2::ZERO);
        };

        let chart = match lookup.get(&mesh_id) {
            Some(ids) if ids.len() == 1 => Some(&self.charts[ids[0]]),
            _ => None,
        };

        match chart {
            Some(chart) => {
                let scale = Vec2::new(
                    chart.final_scale / self.width as f32,
                    chart.final_scale / self.height as f32,
                );

                let atlas_offset = Vec2::new(
                    (chart.placed_offset.0 as f32) / self.width as f32,
                    (chart.placed_offset.1 as f32) / self.height as f32,
                );

                let offset = atlas_offset - chart.chart_uv_min * scale;

                (scale, offset)
            }
            None => (Vec2::ONE, Vec2::ZERO),
        }
    }

    /// Number of vertices (= number of UVs) of the mesh that was passed to `add_mesh`.
    pub fn get_mesh_vertex_count(&self, mesh_id: usize) -> Option<usize> {
        self.mesh_vertex_counts.get(&mesh_id).copied()
    }

    /// Writes the packed (atlas-space, 0..1) UVs of a mesh into `out`.
    ///
    /// `out` must have exactly as many elements as the input mesh had vertices, and the
    /// result is index-for-index compatible with the input mesh, so it can be assigned
    /// directly to `mesh.uv`. Works in both modes. Vertices not referenced by any triangle
    /// are written as (0, 0).
    ///
    /// Returns false if `pack` hasn't succeeded yet, the mesh is unknown, or the length
    /// doesn't match.
    pub fn get_mesh_uvs(&self, mesh_id: usize, out: &mut [Vec2]) -> bool {
        let Some(lookup) = &self.charts_lookup else {
            return false;
        };
        let Some(&count) = self.mesh_vertex_counts.get(&mesh_id) else {
            return false;
        };
        if out.len() != count {
            return false;
        }

        out.fill(Vec2::ZERO);

        if let Some(chart_ids) = lookup.get(&mesh_id) {
            for &ci in chart_ids {
                let chart = &self.charts[ci];
                for (local, &orig) in chart.vertex_map.iter().enumerate() {
                    out[orig as usize] = chart.uvs[local];
                }
            }
        }

        true
    }

    fn try_pack_at_scale(&mut self, scale: f32) -> Option<Vec<(u32, u32)>> {
        let brute_force = self.brute_force;
        let rotate = self.rotate;
        let margin = self.margin;

        self.charts.par_iter_mut().for_each(|chart| {
            chart.scale_uvs_from_base(scale);
            chart.bitmap = Bitmap::rasterize_uvs(&chart.uvs, &chart.indices, margin);
            if rotate {
                chart.rot_bitmap = Bitmap::rasterize_uvs(&chart.rot_uvs, &chart.indices, margin);
            }
        });

        let mut target = Bitmap::new(self.width, self.height);
        if self.tile_w > 0 {
            // 각 타일의 가장자리(경계 열 1개 + inset 픽셀)를 채워 두면 섬은 타일에 걸치지 못하고 가장자리에서 떨어진다
            let (w, h, tw, e) = (self.width, self.height, self.tile_w, self.tile_inset);
            let mut x0 = 0;
            while x0 < w {
                let x1 = (x0 + tw).min(w);
                for y in 0..h {
                    for x in x0..(x0 + e).min(x1) {
                        target.set_pixel(x, y);
                    }
                    for x in x1.saturating_sub(e + 1).max(x0)..x1 {
                        target.set_pixel(x, y);
                    }
                }
                for y in (0..e.min(h)).chain(h.saturating_sub(e)..h) {
                    for x in x0..x1 {
                        target.set_pixel(x, y);
                    }
                }
                x0 += tw;
            }
        }
        let mut placements: Vec<(u32, u32)> = Vec::with_capacity(self.charts.len());

        let mut cursor = (0_u32, 0_u32);
        let mut hole_filling = false;

        for chart in self.charts.iter_mut() {
            let (cw, ch) = (chart.bitmap.width, chart.bitmap.height);

            if cw == 0 || ch == 0 {
                placements.push((0, 0));
                chart.rotated = false;
                continue;
            }
            let fits = cw <= self.width && ch <= self.height;
            let rot_fits = rotate && chart.rot_bitmap.width <= self.width && chart.rot_bitmap.height <= self.height;
            if !fits && !rot_fits {
                return None;
            }

            let start = if brute_force { (0, 0) } else { cursor };

            // 첫 줄부터 훑어 먼저 들어가는 자리(위가 먼저, 같은 줄이면 왼쪽). 돌린 것도 같이 보고 더 앞자리를 고른다
            let try_both = |target: &Bitmap, sx: u32, sy: u32| -> Option<(u32, u32, bool)> {
                let a = if fits { find_placement(target, &chart.bitmap, sx, sy) } else { None };
                let b = if rot_fits { find_placement(target, &chart.rot_bitmap, sx, sy) } else { None };
                match (a, b) {
                    (Some(p), Some(q)) => Some(if (q.1, q.0) < (p.1, p.0) { (q.0, q.1, true) } else { (p.0, p.1, false) }),
                    (Some(p), None) => Some((p.0, p.1, false)),
                    (None, Some(q)) => Some((q.0, q.1, true)),
                    (None, None) => None,
                }
            };

            let placed = try_both(&target, start.0, start.1).or_else(|| {
                if !brute_force && !hole_filling {
                    if self.hole_filling {
                        hole_filling = true;
                        cursor = (0, 0);
                        try_both(&target, 0, 0)
                    } else {
                        None
                    }
                } else {
                    None
                }
            });

            let (ox, oy, rot) = placed?;
            chart.rotated = rot;
            let bm = if rot { &chart.rot_bitmap } else { &chart.bitmap };

            target.paint(bm, ox, oy);
            placements.push((ox, oy));

            if !brute_force {
                cursor = (ox + bm.width, oy);
                if cursor.0 >= self.width {
                    cursor = (0, oy + 1);
                }
            }
        }

        self.target = Some(target);

        Some(placements)
    }

    pub fn get_coverage(&self) -> f32 {
        let Some(target) = &self.target else {
            return 0.0;
        };

        let mut occupied = 0u64;

        for word in &target.pixels {
            occupied += word.count_ones() as u64;
        }

        let total = (target.width as u64) * (target.height as u64);

        if total == 0 {
            0.0
        } else {
            occupied as f32 / total as f32
        }
    }

    #[cfg(test)]
    pub fn charts(&self) -> &[Chart] {
        &self.charts
    }
}

fn find_placement(
    target: &Bitmap,
    chart: &Bitmap,
    start_x: u32,
    start_y: u32,
) -> Option<(u32, u32)> {
    if chart.width > target.width || chart.height > target.height {
        return None;
    }

    let max_x = target.width - chart.width;
    let max_y = target.height - chart.height;

    let mut y = start_y;
    let mut x = start_x;

    if y > max_y {
        return None;
    }
    if x > max_x {
        x = 0;
        y += 1;
        if y > max_y {
            return None;
        }
    }

    loop {
        match target.overlap_skip(chart, x, y) {
            None => return Some((x, y)),
            Some(skip) => {
                x += skip;
                if x > max_x {
                    x = 0;
                    y += 1;
                    if y > max_y {
                        return None;
                    }
                }
            }
        }
    }
}

pub struct Bitmap {
    pub width: u32,
    pub height: u32,
    row_stride: usize,
    pixels: Vec<u64>,
}

impl Bitmap {
    fn new(width: u32, height: u32) -> Self {
        let row_stride = (width as usize + 63) / 64;
        Self {
            width,
            height,
            row_stride,
            pixels: vec![0u64; row_stride * height as usize],
        }
    }

    fn empty() -> Self {
        Self {
            width: 0,
            height: 0,
            row_stride: 0,
            pixels: Vec::new(),
        }
    }

    #[inline]
    fn set_pixel(&mut self, x: u32, y: u32) {
        debug_assert!(x < self.width && y < self.height);

        if x >= self.width || y >= self.height {
            return;
        }

        let wi = y as usize * self.row_stride + x as usize / 64;
        self.pixels[wi] |= 1u64 << (x % 64);
    }

    fn paint(&mut self, other: &Bitmap, ox: u32, oy: u32) {
        let word_off = ox as usize / 64;
        let shift = ox % 64;

        for cy in 0..other.height {
            let ty = oy + cy;
            if ty >= self.height {
                break;
            }
            let trow = ty as usize * self.row_stride;
            let crow = cy as usize * other.row_stride;

            for cw in 0..other.row_stride {
                let word = other.pixels[crow + cw];
                if word == 0 {
                    continue;
                }

                let tw = trow + word_off + cw;

                if tw < self.pixels.len() {
                    self.pixels[tw] |= word << shift;
                }
                if shift > 0 {
                    let hi = word >> (64 - shift);
                    if hi != 0 && tw + 1 < self.pixels.len() {
                        self.pixels[tw + 1] |= hi;
                    }
                }
            }
        }
    }

    fn rasterize(chart: &Chart) -> Self {
        Self::rasterize_uvs(&chart.uvs, &chart.indices, 0)
    }

    /// editor-bake: 여백 margin 픽셀을 둔 래스터 (margin 0 = 원래 rasterize 와 같다)
    fn rasterize_uvs(uvs: &[Vec2], indices: &[u32], margin: u32) -> Self {
        let mut max_x = 0.0_f32;
        let mut max_y = 0.0_f32;
        for uv in uvs {
            max_x = max_x.max(uv.x);
            max_y = max_y.max(uv.y);
        }
        let m = margin as f32;

        let width = ((max_x + 1.5 + 2.0 * m).floor() as i32 + 1) as u32;
        let height = ((max_y + 1.5 + 2.0 * m).floor() as i32 + 1) as u32;

        let uv_offset = Vec2::new(1.0 + m, 1.0 + m);

        let mut bm = Self::new(width, height);

        for chunk in indices.chunks_exact(3) {
            let a = uvs[chunk[0] as usize] + uv_offset;
            let b = uvs[chunk[1] as usize] + uv_offset;
            let c = uvs[chunk[2] as usize] + uv_offset;
            rasterize_triangle_bilinear(a, b, c, &mut bm, m);
        }

        bm
    }

    #[cfg(test)]
    fn get_pixel(&self, x: u32, y: u32) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        let wi = y as usize * self.row_stride + x as usize / 64;
        (self.pixels[wi] >> (x % 64)) & 1 != 0
    }

    #[cfg(test)]
    pub fn save_bmp(&self, path: &str) {
        use image::{GrayImage, Luma};
        let img = GrayImage::from_fn(self.width, self.height, |x, y| {
            Luma([if self.get_pixel(x, y) { 255u8 } else { 0u8 }])
        });
        img.save(path).expect("failed to save bitmap");
    }

    #[inline]
    fn next_free(&self, y: u32, from: u32) -> u32 {
        let row = y as usize * self.row_stride;
        let mut wi = from as usize / 64;
        let mut bit = from % 64;
        while wi < self.row_stride {
            let free = (!self.pixels[row + wi] >> bit) << bit;
            if free != 0 {
                return (wi * 64) as u32 + free.trailing_zeros();
            }
            wi += 1;
            bit = 0;
        }
        (self.row_stride * 64) as u32
    }

    fn overlap_skip(&self, other: &Bitmap, ox: u32, oy: u32) -> Option<u32> {
        let word_off = ox as usize / 64;
        let shift = ox % 64;

        for cy in 0..other.height {
            let ty = oy + cy;
            if ty >= self.height {
                break;
            }
            let trow = ty as usize * self.row_stride;
            let crow = cy as usize * other.row_stride;

            for cw in 0..other.row_stride {
                let word = other.pixels[crow + cw];
                if word == 0 {
                    continue;
                }
                let tw = trow + word_off + cw;
                let col_in_row = (word_off + cw) * 64;

                if tw < self.pixels.len() {
                    let hit = self.pixels[tw] & (word << shift);
                    if hit != 0 {
                        let p = (col_in_row as u32) + hit.trailing_zeros();
                        return Some(self.next_free(ty, p) - p);
                    }
                }
                if shift > 0 {
                    let hi = word >> (64 - shift);
                    if hi != 0 && tw + 1 < self.pixels.len() {
                        let hit = self.pixels[tw + 1] & hi;
                        if hit != 0 {
                            let p = (col_in_row as u32) + 64 + hit.trailing_zeros();
                            return Some(self.next_free(ty, p) - p);
                        }
                    }
                }
            }
        }
        None
    }
}

#[inline(always)]
fn rasterize_triangle_bilinear(a: Vec2, b: Vec2, c: Vec2, bm: &mut Bitmap, pad: f32) {
    let min_x = a.x.min(b.x).min(c.x);
    let max_x = a.x.max(b.x).max(c.x);
    let min_y = a.y.min(b.y).min(c.y);
    let max_y = a.y.max(b.y).max(c.y);

    let tri_min_x = ((min_x - 0.5 - pad).floor() as i32).max(0) as u32;
    let tri_max_x = ((max_x + 0.5 + pad).ceil() as i32).min(bm.width as i32).max(0) as u32;
    let tri_min_y = ((min_y - 0.5 - pad).floor() as i32).max(0) as u32;
    let tri_max_y = ((max_y + 0.5 + pad).ceil() as i32).min(bm.height as i32).max(0) as u32;

    let extent = (max_x - min_x).max(max_y - min_y).max(1.0);
    let eps = 1e-5 * extent;

    let edges = [b - a, c - b, a - c];
    let normals = [
        Vec2 {
            x: -edges[0].y,
            y: edges[0].x,
        },
        Vec2 {
            x: -edges[1].y,
            y: edges[1].x,
        },
        Vec2 {
            x: -edges[2].y,
            y: edges[2].x,
        },
    ];

    // 분리축은 길이 1 로 맞춘다. eps 는 픽셀 단위인데 변의 법선은 변 길이만큼 크므로, 맞추지 않으면 짧고 가느다란 삼각형이
    // "분리됨"으로 잘못 판정돼 점유 픽셀이 사라진다(타일 경계 침범). 길이 0 인 변(같은 점)의 법선은 축에서 뺀다.
    let mut axes = vec![Vec2 { x: 1.0, y: 0.0 }, Vec2 { x: 0.0, y: 1.0 }];
    for n in normals {
        let len = (n.x * n.x + n.y * n.y).sqrt();
        if len > 1e-12 {
            axes.push(Vec2 { x: n.x / len, y: n.y / len });
        }
    }

    for py in tri_min_y..tri_max_y {
        for px in tri_min_x..tri_max_x {
            let rect_min = Vec2 {
                x: px as f32 - 0.5 - pad,
                y: py as f32 - 0.5 - pad,
            };
            let rect_max = Vec2 {
                x: px as f32 + 1.5 + pad,
                y: py as f32 + 1.5 + pad,
            };
            let rect_corners = [
                rect_min,
                Vec2 {
                    x: rect_max.x,
                    y: rect_min.y,
                },
                Vec2 {
                    x: rect_min.x,
                    y: rect_max.y,
                },
                rect_max,
            ];

            let mut separated = false;
            for axis in &axes {
                let tri_proj = [
                    a.x * axis.x + a.y * axis.y,
                    b.x * axis.x + b.y * axis.y,
                    c.x * axis.x + c.y * axis.y,
                ];
                let tri_min_proj = tri_proj[0].min(tri_proj[1]).min(tri_proj[2]);
                let tri_max_proj = tri_proj[0].max(tri_proj[1]).max(tri_proj[2]);

                let rect_proj = [
                    rect_corners[0].x * axis.x + rect_corners[0].y * axis.y,
                    rect_corners[1].x * axis.x + rect_corners[1].y * axis.y,
                    rect_corners[2].x * axis.x + rect_corners[2].y * axis.y,
                    rect_corners[3].x * axis.x + rect_corners[3].y * axis.y,
                ];
                let rect_min_proj = rect_proj[0]
                    .min(rect_proj[1])
                    .min(rect_proj[2])
                    .min(rect_proj[3]);
                let rect_max_proj = rect_proj[0]
                    .max(rect_proj[1])
                    .max(rect_proj[2])
                    .max(rect_proj[3]);

                if tri_max_proj <= rect_min_proj + eps || rect_max_proj <= tri_min_proj + eps {
                    separated = true;
                    break;
                }
            }

            if !separated {
                bm.set_pixel(px, py);
            }
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_create(
    width: u32,
    height: u32,
    iterations: u32,
    brute_force: bool,
    hole_filling: bool,
    split_charts: bool,
    world_scale_exponent: f32,
) -> *mut UVPacker {
    Box::into_raw(Box::new(UVPacker::new(
        width,
        height,
        iterations,
        brute_force,
        hole_filling,
        split_charts,
        world_scale_exponent,
    ))) as *mut UVPacker
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_add_mesh(
    handle: *mut UVPacker,
    positions: *const Vec3,
    position_count: u32,
    uvs: *const Vec2,
    uv_count: u32,
    indices: *const u32,
    index_count: u32,
    scale_multiplier: f32,
    mesh_id: u32,
) {
    let positions =
        unsafe { slice::from_raw_parts(positions as *const Vec3, position_count as usize) };
    let uvs = unsafe { slice::from_raw_parts(uvs as *const Vec2, uv_count as usize) };
    let indices = unsafe { slice::from_raw_parts(indices, index_count as usize) };

    let packer = unsafe { &mut *handle };

    packer.add_mesh(
        positions,
        uvs,
        indices,
        scale_multiplier,
        mesh_id as usize,
        None,
    );
}

/// Same as `uvpacker_add_mesh`, with a per-mesh override of the packer's `split_charts`:
/// `split_mode` 0 = packer default, 1 = scale/offset (whole mesh is one chart), 2 = split charts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_add_mesh_ex(
    handle: *mut UVPacker,
    positions: *const Vec3,
    position_count: u32,
    uvs: *const Vec2,
    uv_count: u32,
    indices: *const u32,
    index_count: u32,
    scale_multiplier: f32,
    mesh_id: u32,
    split_mode: u32,
) {
    let positions =
        unsafe { slice::from_raw_parts(positions as *const Vec3, position_count as usize) };
    let uvs = unsafe { slice::from_raw_parts(uvs as *const Vec2, uv_count as usize) };
    let indices = unsafe { slice::from_raw_parts(indices, index_count as usize) };

    let packer = unsafe { &mut *handle };

    let split = match split_mode {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    };

    packer.add_mesh(
        positions,
        uvs,
        indices,
        scale_multiplier,
        mesh_id as usize,
        split,
    );
}

/// editor-bake: 90도 회전 허용, 섬 둘레 여백(픽셀). 섬을 넣기 전후 언제든, pack 전에 부른다
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_set_options(handle: *mut UVPacker, rotate: bool, margin_px: u32) {
    if handle.is_null() {
        return;
    }
    let packer = unsafe { &mut *handle };
    packer.set_options(rotate, margin_px);
}

/// editor-bake: 가로로 이어 붙인 타일 폭(픽셀)과 타일 가장자리 비움(픽셀). 섬이 타일 경계에 걸치지 않는다. tile_w 0 = 끔. pack 전에 부른다
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_set_tile_width(handle: *mut UVPacker, tile_w: u32, inset: u32) {
    if handle.is_null() {
        return;
    }
    unsafe { &mut *handle }.set_tile_width(tile_w, inset);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_pack(handle: *mut UVPacker) -> bool {
    let packer = unsafe { &mut *handle };
    packer.pack()
}

/// Called on the calling thread at the start of every iteration. Return true to cancel.
pub type UVPackerProgressCallback = extern "C" fn(iteration: u32, iteration_count: u32) -> bool;

/// Same as `uvpacker_pack`, reporting progress through `callback` (may be null).
/// Returns false if packing failed or was cancelled by the callback.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_pack_progress(
    handle: *mut UVPacker,
    callback: Option<UVPackerProgressCallback>,
) -> bool {
    let packer = unsafe { &mut *handle };
    match callback {
        Some(callback) => packer.pack_with_progress(&mut |i, ic| callback(i, ic)),
        None => packer.pack(),
    }
}

#[repr(C)]
pub struct ScaleOffset {
    pub scale: Vec2,
    pub offset: Vec2,
}

/// Only valid for meshes that were packed as a single chart (added without splitting).
/// With chart splitting use `uvpacker_get_mesh_uvs`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_get_scale_offset(
    handle: *mut UVPacker,
    chart: u32,
) -> ScaleOffset {
    let packer = unsafe { &mut *handle };

    let (scale, offset) = packer.get_scale_offset(chart as usize);

    ScaleOffset { scale, offset }
}

/// Returns the vertex count of the mesh registered under `mesh_id` (0 if unknown).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_get_mesh_vertex_count(
    handle: *mut UVPacker,
    mesh_id: u32,
) -> u32 {
    if handle.is_null() {
        return 0;
    }

    let packer = unsafe { &*handle };
    packer.get_mesh_vertex_count(mesh_id as usize).unwrap_or(0) as u32
}

/// Fills `out_uvs` (length `out_count`, must equal the mesh's vertex count) with the packed
/// UVs, index-compatible with the input mesh. Works in both modes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_get_mesh_uvs(
    handle: *mut UVPacker,
    mesh_id: u32,
    out_uvs: *mut Vec2,
    out_count: u32,
) -> bool {
    if handle.is_null() || out_uvs.is_null() {
        return false;
    }

    let packer = unsafe { &*handle };
    let out = unsafe { slice::from_raw_parts_mut(out_uvs, out_count as usize) };

    packer.get_mesh_uvs(mesh_id as usize, out)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_get_coverage(handle: *mut UVPacker) -> f32 {
    if handle.is_null() {
        return 0.0;
    }

    let packer = unsafe { &*handle };
    packer.get_coverage()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvpacker_destroy(handle: *mut UVPacker) {
    if !handle.is_null() {
        let _ = unsafe { Box::from_raw(handle) };
    }
}
