# `soma/algorithms/side_table.hpp`

`detail::side_table`: every side of every cell a rank holds, matched once by its corners, in
parallel on the host: which sides one cell alone has and the cell across each other side.
FemSpace's and FvSpace's setup (`detail::nonconforming`, `detail::split_sides`,
`detail::conforming_skin`, `detail::skin`, `detail::fv_plan`) share it. See
[finite volumes](../../../algorithms/finite-volumes.md) and [finite elements](../../../algorithms/fem.md).

```{doxygenfile} soma/algorithms/side_table.hpp
```
