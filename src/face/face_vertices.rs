use std::collections::BTreeMap;

use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
use usage::Usage;

use crate::{
    brush::{BrushHulls, BrushId},
    face::FaceId,
    FacePlanes, Plane3d, Vector3, EPSILON,
};

pub enum FaceVerticesTag {}
pub enum FaceVertexPlanesTag {}

pub type FaceVertices = Usage<FaceVerticesTag, BTreeMap<FaceId, Vec<Vector3>>>;
pub type FaceVertexPlanes =
    Usage<FaceVertexPlanesTag, BTreeMap<FaceId, Vec<(FaceId, FaceId, FaceId)>>>;

pub fn face_vertices(
    brush_planes: &BTreeMap<BrushId, Vec<FaceId>>,
    face_planes: &FacePlanes,
    brush_hulls: &BrushHulls,
) -> (FaceVertices, FaceVertexPlanes) {
    brush_planes
        .par_iter()
        .flat_map(|(brush_id, face_ids)| {
            let hull = &brush_hulls[brush_id];

            // Build the per-brush plane list by direct lookup. The
            // previous implementation built it by filtering the global
            // `face_planes` map with `face_ids.contains(k)` per entry,
            // which was O(F_total × F_brush) per brush — dense maps
            // (thousands of brushes × tens of thousands of total faces)
            // spent the entire load in this filter. A direct lookup is
            // O(F_brush). Sorting by FaceId keeps the inner p1 × p2
            // iteration order — and therefore `dedup_by`'s consecutive-
            // duplicate collapse — identical to the previous
            // BTreeMap-ordered iteration, so the output is bit-equivalent.
            let mut brush_local: Vec<(FaceId, Plane3d)> = face_ids
                .iter()
                .map(|fid| (*fid, face_planes[fid]))
                .collect();
            brush_local.sort_by_key(|(fid, _)| *fid);

            // Create world vertices via triplanar intersection
            face_ids.par_iter().map(move |face_id| {
                let plane = &face_planes[face_id];
                let p0_id = *face_id;
                let p0 = *plane;
                let mut verts: Vec<((FaceId, FaceId, FaceId), Vector3)> = brush_local
                    .iter()
                    .flat_map(|(p1_id, p1)| {
                        brush_local.iter().filter_map(move |(p2_id, p2)| {
                            let position = triplanar_intersection(&p0, p1, p2)?;
                            if !hull.contains(&position) {
                                return None;
                            }
                            Some(((p0_id, *p1_id, *p2_id), position))
                        })
                    })
                    .collect();
                verts.dedup_by(|(_, lhs), (_, rhs)| lhs == rhs);
                let (vert_planes, verts) = verts.into_iter().unzip();
                ((*face_id, verts), (*face_id, vert_planes))
            })
        })
        .unzip()
}

#[cfg(test)]
mod tests {
    use crate::GeoMap;
    use shalrath::repr::Map;
    use std::collections::BTreeSet;

    /// A single cube brush in worldspawn (same face-plane ordering used in
    /// the upstream shalrath tests). Six faces, eight unique world corners.
    const CUBE_MAP: &str = "{\n\"classname\" \"worldspawn\"\n\"_tb_textures\" \"textures\"\n{\n\
        ( -64 64 -16 ) ( -64 64 16 ) ( -64 -64 16 ) foo 0 0 0 1 1\n\
        ( 64 -64 16 ) ( 64 -64 -16 ) ( -64 -64 -16 ) foo 0 0 0 1 1\n\
        ( -64 -64 -16 ) ( 64 -64 -16 ) ( 64 64 -16 ) foo 0 0 0 1 1\n\
        ( 64 64 16 ) ( 64 -64 16 ) ( -64 -64 16 ) foo 0 0 0 1 1\n\
        ( 64 64 -16 ) ( 64 64 16 ) ( -64 64 16 ) foo 0 0 0 1 1\n\
        ( 64 64 -16 ) ( 64 -64 -16 ) ( 64 -64 16 ) foo 0 0 0 1 1\n\
        }\n}\n";

    /// `face_vertices` on a cube must yield six faces, four corners each,
    /// covering eight unique world positions. This is the cheapest test
    /// that fails if the per-brush plane lookup ever regresses (e.g. by
    /// shrinking to fewer planes than the brush actually has, or by
    /// pulling planes from other brushes).
    #[test]
    fn cube_brush_yields_six_quads_eight_unique_corners() {
        let shalrath_map: Map = CUBE_MAP.parse().expect("parse map");
        let geomap = GeoMap::new(shalrath_map);

        let face_planes = crate::face::face_planes(&geomap.face_planes);
        let brush_hulls = crate::brush::brush_hulls(&geomap.brush_faces, &face_planes);
        let (face_vertices, _) =
            super::face_vertices(&geomap.brush_faces, &face_planes, &brush_hulls);

        assert_eq!(
            face_vertices.len(),
            6,
            "cube has 6 faces, got {}",
            face_vertices.len(),
        );

        // Every face is a quad: shambler emits triplanar-intersection hits
        // including the (p0, p1, p2) and (p0, p2, p1) symmetric duplicates,
        // so the raw per-face vertex count is 4 * 2 == 8 (one corner reached
        // twice through the two plane orderings). The downstream `dedup_by`
        // is consecutive-only and doesn't collapse the non-adjacent symmetric
        // pairs — `face_indices` does that later via the angular sort. So
        // here we just check >= 4 (a degenerate face would return < 4) and
        // that the SET of positions covers exactly the 4 face corners.
        for (face_id, verts) in face_vertices.iter() {
            assert!(
                verts.len() >= 4,
                "face {face_id:?} has only {} vertices (cube face should reach all 4 corners)",
                verts.len(),
            );
            let unique: BTreeSet<(i32, i32, i32)> = verts
                .iter()
                .map(|v| {
                    (
                        (v.x * 1000.0) as i32,
                        (v.y * 1000.0) as i32,
                        (v.z * 1000.0) as i32,
                    )
                })
                .collect();
            assert_eq!(
                unique.len(),
                4,
                "face {face_id:?} should touch exactly 4 unique corners, got {}",
                unique.len(),
            );
        }

        // Across all faces, the cube has exactly 8 unique corners.
        let all_unique: BTreeSet<(i32, i32, i32)> = face_vertices
            .values()
            .flat_map(|vs| vs.iter())
            .map(|v| {
                (
                    (v.x * 1000.0) as i32,
                    (v.y * 1000.0) as i32,
                    (v.z * 1000.0) as i32,
                )
            })
            .collect();
        assert_eq!(
            all_unique.len(),
            8,
            "cube should have 8 unique world corners, got {}",
            all_unique.len(),
        );
    }
}

pub fn triplanar_intersection(p0: &Plane3d, p1: &Plane3d, p2: &Plane3d) -> Option<Vector3> {
    let n0 = p0.normal();
    let n1 = p1.normal();
    let n2 = p2.normal();

    let denom = n0.cross(n1).dot(n2);

    if denom < EPSILON {
        return None;
    }

    Some(
        (n1.cross(n2) * p0.distance()
            + n2.cross(n0) * p1.distance()
            + n0.cross(n1) * p2.distance())
            / denom,
    )
}
