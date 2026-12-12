# CAD models

`soma::geom` ties meshes to boundary representation (B-rep) geometry: the solids and sheets of CAD
systems, or the simple shapes SOMA's own meshes lie on. A model is held as flat arrays that every
MPI rank keeps a copy of and that a GPU can evaluate; a mesh's vertices are classified on the
model's nodes, edges and faces, and snapped back onto them after refinement or smoothing moves
them off.

```cpp
#include "soma/geom/classify.hpp"
#include "soma/geom/egads.hpp"

const soma::geom::Model wing = soma::geom::load_egads(comm, "wing.egadslite");  // every rank
soma::geom::classify(comm, mesh, wing);              // vertices and cells, from coordinates
auto fine = soma::refine_quads(comm, mesh, marks);   // cells keep their faces
fine.mesh.add_ghosts(comm, {1, 0});
soma::geom::complete(comm, fine.mesh, wing);         // the new vertices, from their cells
soma::geom::snap(comm, fine.mesh, soma::geom::DeviceModel<Kokkos::HostSpace>(wing));
soma::QualitySmoothOptions o;
const auto held = soma::geom::fixed_vertices(fine.mesh);   // the model's nodes and edges stay
o.fixed = held;
soma::quality_smooth(comm, fine.mesh, o);
soma::geom::snap(comm, fine.mesh, soma::geom::DeviceModel<Kokkos::HostSpace>(wing));  // back on the faces
```

```{figure} ../figures/img/geom-pipeline.svg
:alt: Two rows of boxes. Top row, every rank holds the model: STEP, IGES or .egads files go through full EGADS once to an .egadslite stream; rank 0 reads it and broadcasts it; every rank builds a Model of flat arrays and a DeviceModel for the host, CUDA or SYCL. An arrow from the Model goes down to the second row, the mesh on the model: classify by coordinates, refine, complete from cells, snap, quality_smooth, with an arrow back from quality_smooth to snap.
:width: 100%

The pipeline. A CAD file is exported once by full EGADS; from then on each rank holds the same
model (one broadcast) and every step on the mesh is collective, its result the same on any number
of ranks.
```

This page is both the user's guide and the design: what is built and tested now, how it is meant
to grow (CPU and MPI first, then one device, then several devices with MPI), and what is still
open.

## Why EGADSlite, and what of it SOMA uses

EGADS, the geometry kernel of the Engineering Sketch Pad (Haimes and Dannenhoffer), wraps
OpenCASCADE in about a hundred C calls. EGADSlite is its read-only subset without OpenCASCADE: it
reads a model that full EGADS exported (`EG_exportModel`) and evaluates it with its own code,
B-splines and NURBS included. It was written for meshing on HPC machines, a model broadcast to
every rank as one byte stream [1]. NVIDIA's usd-brep (the SMLib kernel, open since October 2026) is
a full modelling kernel behind USD; it has no batched or device evaluation and no STEP reader in
its API yet, so it is left as a possible importer for later.

SOMA uses EGADSlite as an *importer* only. `soma::geom::Model` holds the geometry in EGADS's own
layouts, word for word, and SOMA evaluates it with its own code (`soma/geom/eval.hpp`): every
function is `KOKKOS_INLINE_FUNCTION`, takes a `ModelView` of plain arrays, and runs unchanged on the
host, under CUDA and under SYCL. Haimes noted that EGADSlite's per-entity API is "difficult to be
performant in GPUs" [2]; flat arrays and fixed-size work avoid it. NASA's own device port of
EGADSlite (GUDA [3]) is not public; if it becomes so, it can sit behind the same `ModelView`.

## The model

`ModelParts` is what an importer or a builder fills in, and what `to_bytes` writes:

- geometry records, each a kind (line, circle, ellipse, parabola, hyperbola, B-spline curve,
  offset curve; plane, sphere, cylinder, cone, torus, revolution, extrusion, B-spline surface,
  offset surface), its dimension (2 for pcurves), a parameter range, periodic flags, an optional
  reference (the curve an extrusion sweeps, say) and its integers and reals;
- nodes (a point), edges (a curve over a range between one or two nodes; degenerate edges, a
  sphere's poles, have none), faces (a surface, a sense and loops of edge uses, each with its
  pcurve where it has one) and bodies (lists of faces);
- a tolerance for every node, edge and face (EGADS's own, for imported models).

```{figure} ../figures/img/geom-cylinder-model.png
:alt: Left, a cylinder shaded blue on its side and green on its top cap, with black circles at the rims, a dashed vertical seam line and two square nodes where the seam meets the rims. Middle, the side face's parameter rectangle, u from 0 to 2 pi and v from 0 to 2, its trimming loop drawn with arrows along the bottom, up the right seam, back along the top and down the left seam. Right, the top cap's loop in its (u, v): a circle of 48 points.
:width: 100%

`cylinder_model(1.5, 2)`: three faces, three edges, two nodes (a). The side's surface is periodic
in u, so its one seam edge appears twice in its trimming loop, at u = 0 and u = 2π (b); the
rim circles are one-node edges, and each cap's loop is its circle's pcurve, kept as a polygon of
`trim_samples` points (c).
```

`Model` checks the parts (indices, sizes, knots, degrees up to `max_degree`, finite numbers) and
derives the rest: each face's trimming loops as polygons in (u, v), the edges at each node and the
faces on each edge, which edges are seams, and a box about every entity. Models are immutable;
`digest` (64-bit FNV-1a of the bytes) is how ranks check they hold the same one.

Models come from three places: `load_egads` and `egads_model` (`SOMA_ENABLE_EGADS`), the shapes
of `soma/geom/shapes.hpp` (`sphere_model`, `box_model`, `cylinder_model`, each analytic or as
rational B-splines), and any code that fills `ModelParts`. STEP, IGES and native `.egads` files
need full EGADS once, to export an `.egadslite` stream.

### Every rank holds the model

`replicate` broadcasts one rank's bytes; `load_egads` reads the file on one rank and broadcasts it.
Replication is the default the EGADSlite authors recommend [1]: even the High Lift workshop's
413-face model is small beside its surface mesh, and partial models break global queries
(containment, the nearest face of a vertex migration moved). A partitioned model (the faces each
rank's vertices touch) is kept for later, should a model's cost ever matter; the classification
fields below already name entities by index, which is what such a split would need.

`attach` keeps a model in the mesh value `soma:brep`, so mirrors, merges, migration and SOMA files
carry it with the mesh.

## Evaluation and projection

`curve_point` and `surface_point` give a point and its derivatives to second order; B-splines
follow Piegl and Tiller [4] (rational ones by algorithms A4.2 and A4.4). `face_normal` turns by the
face's sense; `face_curvature` gives principal curvatures from the fundamental forms.

`project_edge` and `project_face` find the nearest point by a damped Newton method on half the
squared distance (Levenberg and Marquardt where the Hessian is not positive definite, at a pole),
from a guess or from the nearest of a fixed set of seeds (17 along an edge; the centres of an
8 x 8 grid on a face, never on the range's edges). Near convergence the squared distance cannot see
the last digits of the foot point, so a step that leaves it level within rounding is still taken
when it makes the gradient smaller; projections then reach a few units of rounding. A point whose
foot lies outside a face's trimmed region goes to the nearest point of the face's edges.

## Classification

Fields, each rank's copy of a vertex holding its owner's values:

| Field | On | Type | Holds |
| --- | --- | --- | --- |
| `geom:entity` | vertices | `i32` x 2 | (dimension, index) of the entity; (-1, -1) for none, the default |
| `geom:param` | vertices | `f64` x 2 | t on an edge, (u, v) on a face |
| `geom:face` | cells of a surface mesh | `i32` x 1 | the face the cell lies on |

`classify` decides each vertex from its coordinates: a node within tolerance, else an edge within
tolerance, else the nearest face. A cell lies on the face its corners' entities share, the one
nearest its centroid where they share more. Seams (an edge one face uses twice, where a periodic
surface is cut) are not features: vertices on them are the face's, free to move across.

```{figure} ../figures/img/geom-cylinder-classified.png
:alt: Two views of a quad mesh of the cylinder. Left, cells coloured by model face, the side blue and the top cap green; black squares at the two nodes, orange circles along the rim circles, small blue dots elsewhere, including along the seam. Right, the same cells coloured by which of four ranks owns them.
:width: 100%

A quad mesh of the cylinder (16 cells around, 4 along, O-grid caps) classified on four ranks:
cells on the side or a cap (a), vertices on the nodes, on the rim circles or on faces; the seam's
vertices are the side's. The ranks' parts (b) change nothing: every vertex is classified the same,
bit for bit, as on one rank.
```

After refinement coordinates are the wrong guide: the new vertex at a third of a chord of a curved
rim lies in the cap's plane, nearer the cap than the rim. Refinement already gives cells their
parent's `geom:face` and new vertices the default (-1, -1), so `complete` classifies those
vertices from their cells instead: one face and not on the mesh's skin, that face; otherwise the
nearest model edge that every one of those faces bounds. It needs a ghost layer through vertices on
more than one rank, so that each owned vertex sees all its cells.

```{figure} ../figures/img/geom-complete-snap.png
:alt: Three top views of the same sector of the refined top cap near its rim, with the model's circle dotted. Left, vertices classified by coordinates: the new rim vertices, which sit on chords inside the circle, are marked as on a face. Middle, the same vertices completed from their cells are marked as on an edge. Right, after snapping they sit on the dotted circle.
:width: 100%

Refined into nine, the cap's new rim vertices sit on chords, inside the circle. Classified by
their coordinates they lie on the cap (a), and snapping would keep the rim a polygon; `complete`
puts them on the rim from their cells (b); `snap` then moves them onto the circle (c).
```

`snap` moves classified vertices onto their entities in the mesh's own memory space, Newton started
from the vertex's parameters; every vertex (ghosts and shared copies too) from its own values, so
copies agree without communication. `fixed_vertices` holds the nodes and edges for
`quality_smooth`, which moves vertices in tangent planes; `snap` then puts face vertices back.

## Verification

The tests come in stages, each on a build that the one before has passed: on the CPU, on one
rank and then on several (`test_geom_model`, `test_geom_parallel`, `test_geom_egads`); then on one
device; then on several devices, one per rank (`test_geom_device`, built only where Kokkos has a GPU
backend, at 1, 2 and 4 ranks).

| Test | What it checks |
| --- | --- |
| `test_geom_model` | every kind against closed forms; identities that hold exactly (an extruded circle is the cylinder, a revolved slant the cone, an offset sphere the larger sphere, the rational arcs circles); derivatives against central differences; principal curvatures of the sphere, cylinder, plane and torus; projections onto closed-form foot points to 1e-14 of the radius; trimming; bytes; refusals |
| `test_geom_parallel` | replication from any rank; box, cylinder and cubed-sphere meshes classified, refined, completed and snapped, the same gid for gid and bit for bit on 1, 2, 3, 4, 5, 7 and 8 ranks; refined rims on their circles; the sphere model's snap against `refine_quads`'s own radial projection; smoothing that holds the edges; models carried by the mesh |
| `test_geom_egads` | nine EGADSlite models (box, cylinders, a sphere with poles, a cone with an apex, a nozzle of B-splines, tori and cones, a 64-face part, multi-body assemblies) against EGADSlite's own evaluation (points and five derivatives); projections; EGADS's tessellations of seven of them (23,004 vertices) classified exactly as EGADS placed each vertex; those tessellations refined twice, completed and snapped, every vertex on its entity as EGADSlite evaluates it, inside its face by EGADSlite's own test, the same on 1 to 4 ranks |
| `test_geom_device` | every kind's evaluation and projection in the default execution space against the host (one device), and a distributed mesh snapped on the devices against the host (several) |

```{figure} ../figures/img/geom-egads-models.png
:alt: Two shaded CAD parts drawn as triangle meshes. Left, a nozzle whose faces are coloured by surface kind, planes grey, cones orange, tori green and B-spline surfaces pink, with the model's edges in black. Right, a part of 64 faces, mostly tori, with its edges in black.
:width: 100%

Two of the EGADSlite models, each EGADS's tessellation classified, refined once, completed and
snapped on four ranks; faces coloured by the kind of their surface, the model's edges in black.
Every vertex lies on its face or edge as EGADSlite evaluates it.
```

```{figure} ../figures/img/geom-egads-agreement.svg
:alt: A strip chart on a log scale. For each of nine models, points for each face and each edge give the largest relative difference between SOMA's evaluation and EGADSlite's. All lie between about 1e-17 and 1e-13, below the dashed test bound at 1e-11; many sit near double epsilon, and open markers at the bottom count entities where the two agree exactly.
:width: 85%

SOMA's own evaluators against EGADSlite's: for each face (9 x 9 points, the point and its five
derivatives) and each edge (17 points, the point and two derivatives), the largest difference
relative to 1 + |EGADSlite's value|. Open markers count entities where the two agree to the bit.
```

Where the test models come from: the `.egadslite` files of the PETSc distribution of EGADS
(github.com/bldenton/EGADSlite, `examples/`); point `SOMA_EGADS_TEST_DIR` at them.

Not yet verified: the device stages (CUDA on Perlmutter, SYCL on Aurora). `test_geom_device`
compares the default execution space with the host within 1e-10 (a GPU's `sin`, `cos` and `sqrt`
need not round as the host's library does); it has not run yet. Every kernel already takes a
`ModelView` of plain arrays, so the device stages test code that the CPU stage has run. ESP's own spelling of EGADSlite (`EG_` names) builds through the same code but has
not been built here; PETSc's (`EGlite_`) has.

## Limits now

- `classify` runs on host threads and tries every entity whose box is near (no spatial index):
  fine for thousands of faces and millions of vertices on a node, not yet for more.
- Trimming tests use polygons of `trim_samples` points per edge use: exact for straight pcurves,
  within the chords' sagitta otherwise.
- Offset curves and surfaces have second derivatives by central differences.
- B-splines up to degree `max_degree` (15); multi-segment Bezier geometry is refused.
- `complete` is for surface meshes (dimension 2); volume meshes need their boundary faces
  classified, which SOMA derives rather than stores.

## Plan

The order of the work, each stage on the tests of the one before:

| Stage | Where | Tests |
| --- | --- | --- |
| 1 | CPU, one rank, then MPI (now) | `test_geom_model`, `test_geom_parallel` (1 to 8 ranks), `test_geom_egads` (1 to 4) |
| 2 | one device (an A100 on Perlmutter, a PVC tile on Aurora) | stage 1 on the GPU build, and `test_geom_device.np1` |
| 3 | several devices, one per rank | `test_geom_device.np2` and `.np4`, then stage 1's parallel tests on the GPU build |

Then the features:

1. **Phase 1, the host pipeline on real cases.** `quality_smooth` moving face vertices in (u, v)
   (or reprojecting each trial step), instead of smoothing then snapping; `geom:` fields and
   `soma:brep` through SOMA files and somaview; refinement passing a new vertex's parents to field
   rules, so that `complete` needs no ghost layer; size fields from curvature
   (h = sqrt(8 r delta) for a chordal deviation delta).
2. **Phase 2, the device pipeline** (after stage 3). Classification by a bounding volume hierarchy of entity
   boxes (ArborX where enabled) in kernels; `complete` in kernels; vertices whose projection fails
   (status 2) gathered to the host and retried there with more seeds or EGADSlite's own inverse
   evaluation; scaling runs on Perlmutter and Aurora with the CONUS-scale meshes.
3. **Phase 3, geometry for high order and harder CAD.** Curved boundaries for SOMA's high-order
   elements (edge and face nodes placed by evaluating at their parameters, checked by the scaled
   Jacobian); EGADS's effective topology to absorb sliver faces; a partitioned model if one ever
   costs too much; a usd-brep importer once its kernel is documented as thread safe.

## References

1. R. Haimes and J. F. Dannenhoffer, *EGADSlite: A Lightweight Geometry Kernel for HPC*, AIAA
   2018-1401 (2018), doi:10.2514/6.2018-1401.
2. R. Haimes, abstract for Tetrahedron VIII (tetrahedron.nekmesh.info): EGADSlite's two
   assumptions, all partitions holding all the geometry and the API's cost on GPUs.
3. W. T. Jones, *GUDA*, AIAA 2026-1214 (2026), doi:10.2514/6.2026-1214: EGADSlite geometry
   interrogation and inverse evaluation on NVIDIA GPUs.
4. L. Piegl and W. Tiller, *The NURBS Book*, 2nd ed., Springer (1997).
5. NVIDIA, usd-brep documentation, nvidia-omniverse.github.io/usd-brep (v1.0, October 2026).
