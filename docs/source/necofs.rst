NECOFS: Northeast Coastal Ocean Forecast System (FVCOM)
=======================================================

As of 2026-10-06. Mesh and archive facts on this page were read from the SMAST THREDDS server on
that date (the 2026-10-01 history file and the archive catalogue); the monthly hindcast entries
were read on 2026-10-31.

NECOFS is the recommended parent ocean from New York Harbor northward, and the only forcingkit
donor that delivers the ``z-v3`` parent store: u, v, temperature, salinity and sea surface height
on a regular longitude/latitude grid and fixed depths in metres, streamed to disk one hour at a
time.

System overview
---------------

`NECOFS <https://fvcom.smast.umassd.edu/?p=20>`__ is an operational forecast system developed by
the `University of Massachusetts Dartmouth School for Marine Science and Technology
<https://www.umassd.edu/smast/>`__ (SMAST) and the `Woods Hole Oceanographic Institution
<https://www.whoi.edu/>`__, and served from SMAST. Its operation is supported by the `Northeastern
Regional Association of Coastal Ocean Observing Systems <https://neracoos.org/>`__ (NERACOOS).
It is built on `FVCOM <https://fvcom.smast.umassd.edu/>`__, the unstructured-grid, finite-volume,
free-surface, primitive-equation coastal ocean model introduced by `Chen, Liu and Beardsley
(2003) <https://doi.org/10.1175/1520-0426(2003)020%3C0159:AUGFVT%3E2.0.CO;2>`__ and developed by
Changsheng Chen's group at SMAST with Robert C. Beardsley at WHOI. forcingkit reads its **GOM7**
configuration, which
spans the Gulf of Maine, Georges Bank, southern New England, Long Island Sound, New York Harbor
and the Mid-Atlantic Bight shelf.

Unlike NYOFS (:doc:`nyofs`), NECOFS carries temperature and salinity, so one donor supplies every
field a baroclinic child model needs.

Underlying model
~~~~~~~~~~~~~~~~

- **Hydrodynamic model**: FVCOM, 3D, free surface, hydrostatic.
- **Mesh**: unstructured triangles. Scalars (``zeta``, ``temp``, ``salinity``, ``h``) live on the
  207,081 *nodes*; velocities (``u``, ``v``, ``ww``) and depth-averaged velocities (``ua``,
  ``va``) live on the 371,290 *elements* (triangle centroids). ``nv`` lists each element's three
  nodes (one-based).
- **Vertical coordinate**: sigma, 45 layers (``siglay``, layer centres) between 46 levels
  (``siglev``), negative downward: about -0.011 for the top layer to -0.989 for the bottom one.
  ``siglay`` is stored per node.
- **Time**: seconds since 1858-11-17 00:00 (Modified Julian Day origin), with the integer pair
  ``Itime``/``Itime2`` alongside; forcingkit drops the pair and decodes ``time``.

Mesh resolution
~~~~~~~~~~~~~~~

Element size, as the equivalent edge length :math:`\sqrt{2A}` of each triangle of area *A*:

.. list-table::
   :header-rows: 1
   :widths: 46 14 14 13 13

   * - Region (element centroids inside)
     - Elements
     - 10th pct.
     - Median
     - 90th pct.
   * - Whole mesh, [-77.96, 31.84, -56.85, 46.15]
     - 371,290
     - 197 m
     - 473 m
     - 2832 m
   * - New York Harbor, [-74.3, 40.4, -73.8, 40.9]
     - 7,325
     - 133 m
     - 254 m
     - 797 m
   * - Long Island Sound, [-73.8, 40.8, -72.0, 41.4]
     - 8,563
     - 164 m
     - 608 m
     - 1579 m

The fetcher declares 200 m and the domain [-77.0, 35.0, -65.0, 46.0] for ranking (see
:doc:`fetchers`); the mesh itself reaches further offshore.

Where the data lives
--------------------

All access is OPeNDAP from ``http://www.smast.umassd.edu:8080/thredds/dodsC/models/fvcom/NECOFS/``.

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Product
     - Path
     - Contents
   * - Daily history
     - ``Archive/necofs_history/NECOFS_GOM7_{yyyy}_{mm}_{dd}.nc``
     - 24 hourly records. The file stamped day *D* holds D-1 01:00 to D 00:00 (UTC), so the record
       at midnight is in the file of the same date and every other hour of *D* is in the file of
       *D* + 1.
   * - Monthly hindcast, GOM7 mesh
     - ``Archive/Seaplan_33_Hindcast_v1/necofs_{yyyy}/NECOFS_{yyyy}{mm}.nc``
     - 2017 to 2024 (as of 2026-10-31). Hourly, from 00:00 on the 1st to 00:00 on the 1st of the
       next month (745 records for a 31-day month); same mesh and variables as the daily history.
   * - Monthly GOM7 archive
     - ``Archive/NECOFS_GOM/{yyyy}/necofs_{yyyy}{mm}.nc``
     - All twelve months of 2025 (as of 2026-11-17). The GOM7 system's own output concatenated by
       month, on the same mesh as the GOM7-mesh hindcast (node and element coordinates, ``nv``,
       ``h`` and ``siglay`` identical) with the same variables and time units. Hourly, from 00:00
       on the 1st to 23:00 on the last day (744 records for a 31-day month), so the 00:00 record
       of the next month is read from the next month's file.
   * - Monthly hindcast, GOM3 mesh
     - ``Archive/Seaplan_33_Hindcast_v1/gom3_{yyyy}{mm}.nc``
     - 1978 to 2016, on the coarser GOM3 mesh (48,451 nodes against GOM7's 207,081), with the same
       variable names and times in days rather than seconds.
   * - Rolling forecast
     - ``Forecasts/NECOFS_GOM7_FORECAST.nc``
     - The current run; 193 time records on 2026-10-06.

The history archive held 577 files on 2026-10-06, from 2025-01-01 to 2026-10-05. **66 days are
missing**. A run that needs a 2025 day among them reads the monthly GOM7 archive instead; one that
needs a 2026 day cannot be built from NECOFS:

- 2025-01-12 to 2025-01-25 (14 days, the longest gap);
- 2025: 03-08, 04-01, 04-13, 05-22, 05-24 to 05-26, 06-06, 06-08, 06-14, 06-23, 07-27, 07-29,
  08-31, 09-05 to 09-06, 09-15, 09-20, 10-15 to 10-17, 10-26, 12-11 to 12-12, 12-14;
- 2026: 01-03, 02-16, 02-25, 03-08, 03-24, 05-16 to 05-17, 05-28, 06-06 to 06-09, 06-17,
  07-02 to 07-03, 07-13 to 07-15, 08-25.

Dates before 2025 come from the monthly hindcast (``Seaplan_33_Hindcast_v1``). There is no hindcast
for 2025 yet, so the 2025 gaps above are filled from the monthly GOM7 archive (``NECOFS_GOM``);
the 2026 gaps still cannot be filled. Because each history file also holds the first hour of its
own date, a missing file *D* removes hours 01:00 to 23:00 of *D* - 1 and the
00:00 record of *D*. The ``necofs_2022`` folder also holds an empty stray, ``NECOFS_2022010.nc``,
beside the real ``NECOFS_202210.nc``; forcingkit never asks for it.

How forcingkit reads it
-----------------------

``forcingkit.fetchers.necofs.iter_parent(start_date, duration_hours, bbox, pad_cells=3,
vertical_spacing_m=2.0, z_bands=None)`` is a generator; the dispatcher writes what it yields straight to disk.

1. **File choice.** For each hour the fetcher picks the history file that holds it and probes
   it (an HTTP request for its ``.dds``, 5 s timeout). If that probe fails, it probes the monthly
   hindcast file for the month and, from 2025, the monthly GOM7 archive file (30 s timeout each;
   files seen to exist are remembered), and failing that opens the rolling forecast, which serves recent hours and fails for older ones. The store
   records the first file read as ``necofs_product`` and ``necofs_url``. A window that crosses the
   GOM3 to GOM7 mesh change (the end of 2016) is refused; request it in two parts.
2. **Target grid.** A regular 0.002 degree longitude/latitude grid (about 170 m east-west and
   220 m north-south at 41 N) covering the request box plus ``pad_cells`` cells on every side, so
   the parent brackets the child.
3. **Horizontal interpolation, built once per request.** Node fields are interpolated linearly
   within the mesh element that contains each target point (``MeshBarycentric``), as FVCOM itself
   interpolates within an element. A target inside no element (land, or outside the mesh) is NaN.
   This matters along the coast: a plain Delaunay triangulation of the nodes would also span the
   land between them (a peninsula, an island, the shore between two estuaries) and fill it with
   values blended across it. Element fields (``u``, ``v``, ``ww``) are interpolated linearly over a
   triangulation of the element centroids, then masked to the same wet points.
4. **Vertical coordinate.** Each hour, every column's layer depths are computed from the free
   surface: :math:`z = \sigma (h + \zeta) + \zeta`. Fields are interpolated linearly onto fixed
   levels every ``vertical_spacing_m`` metres, from the surface to the deepest bed in the box.
   Above the shallowest layer centre the top value is used, below the deepest one the bottom
   value; levels below the local bed are NaN. ``z_bands`` sets finer levels near the surface
   (`Near-surface levels`_).
5. **Records.** ``duration_hours`` hourly records from ``start_date``, computed in parallel
   (``FORCINGKIT_MAX_WORKERS`` threads, default 4) in batches of that size, so memory holds at
   most that many hours at once.

Any unreachable file, missing hour or failed interpolation raises. The writer then deletes the
partial store, so a store either has every requested hour or does not exist.

Upstream reads and the upstream archive
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Only the mesh columns the interpolation uses are read: the nodes of the elements that contain a
target point and the element centroids of the triangles around them. Through 0.27.0 each hour read
``u``, ``v``, ``ww`` on all 371,290 elements and ``temp``, ``salinity``, ``zeta`` on all 207,081
nodes, about 275 MB; a 0.6 x 0.35 degree shelf box needs 561 node and 1,115 element columns,
about 0.8 MB. GOM7 numbers a shelf box's columns across a span of 10,000 to 30,000 indices, so
they are read as short runs (gaps up to 256 merged), for up to 24 records per request. The values
are identical to the whole-domain read.

SMAST's read time follows the records and layers a request touches more than its bytes: on
2026-12-07 a cold 6 h parent build took 8.3 to 8.8 s per hour against 9.3 to 9.9 s with whole
fields. What saves time is not reading again. Columns read from the three archive products
(Seaplan hindcast, monthly GOM7 archive, GOM7 daily history) are kept in the upstream archive,
``$FORCINGKIT_UPSTREAM_ARCHIVE`` (default ``$FORCINGKIT_CACHE_DIR/upstream``):

.. code-block:: text

   necofs/<url digest>/
       file.json                   url, product, vintages in order, current vintage
       v20261207T140542Z-aae82416/ first seen (UTC) and fingerprint digest
           fingerprint.json        the fingerprint, first_seen, last_verified (daily)
           u/00000.npz ...         per variable and block of 24 records: columns, fetch times, values
           h/static.npz ...        static variables
           sealed.json             once superseded: sealed time and sha256 of every entry

A later build (another ``z_bands``, a dr and a pin pass over overlapping boxes, a native volume)
reads only the columns and records missing; the same 6 h built from the archive took 1.6 s per
hour, nearly all of it interpolation. The rolling forecast is rewritten every cycle and is not
archived.

A vintage is identified by a fingerprint: the time axis (length and ends), the mesh sizes and the
global attributes, all read when the file is opened, so checking it costs no request. SMAST's
``history`` attribute records when ``ncrcat`` wrote the file. When a file's fingerprint changes,
its current vintage is sealed (entries made read-only, a sha256 manifest written) and kept, and a
new vintage becomes current, with a warning naming the attributes that changed. Within a vintage
entries only grow: the value of a column and record, once written, never changes. Nothing is
evicted, and the service's cache purge leaves the archive in place; a 0.6 x 0.35 degree box takes
about 20 MB per day of records. ``FORCINGKIT_NECOFS_ARCHIVE=0`` turns the archive off.

Every product names its upstream bytes. Parent stores (``iter_parent`` through the service, and
``fetch_necofs_boundary_conditions``) and volumes carry an ``upstream`` attribute, a JSON list
with one entry per file read:

.. code-block:: json

   [{"url": ".../necofs_history/NECOFS_GOM7_2025_08_30.nc", "product_id": "necofs_history",
     "product": "GOM7 daily history", "collection": "necofs_history",
     "file": "NECOFS_GOM7_2025_08_30.nc", "modified_utc": "2025-08-30T14:17:10+00:00",
     "vintage": "v20261207T140542Z-aae82416",
     "records": ["2025-08-29T16:00:00", "2025-08-29T20:00:00"],
     "retrieved_utc": ["2026-12-07T14:05:42+00:00", "2026-12-07T14:05:49+00:00"]}]

``product_id`` is one of ``necofs_history``, ``necofs_gom7_archive``, ``necofs_seaplan_hindcast``,
``necofs_gom7_forecast`` and ``necofs_file``: forcingkit's own ids. ``collection`` and ``file`` are
SMAST's names, as its THREDDS catalog lists them: ``Seaplan_33_Hindcast_v1``, ``NECOFS_GOM`` and
``necofs_history`` under ``NECOFS/Archive``, ``NECOFS_GOM7_FORECAST`` for the rolling forecast,
none for a local file. ``modified_utc`` is when SMAST last wrote the file: the ``Last-Modified``
header of THREDDS's HTTP file service, the same date the catalog lists as ``modified``. It is read
with one HEAD request per archived vintage and kept in the vintage's ``fingerprint.json``, so a
product built later from the archive names the file it holds; it is ``null`` when the server gives
no date. A rewritten file is a new vintage and gets its own date. The date is not the model run's:
``Seaplan_33_Hindcast_v1/necofs_2022/NECOFS_202208.nc`` was written on 2026-02-18, by a rerun
whose ``history`` reads "model started at: 04/02/2026". ``retrieved_utc`` is the first and last
time the entry's records were fetched from SMAST. The archive stamps each record and column when it is
fetched, so a product built later from the archive names the original download, not its own
build time. A file that is not archived (the rolling forecast, a local file) has ``"vintage": null``,
is named by its ``first_record`` and a ``fingerprint_digest`` instead, and has ``retrieved_utc``
spanning its read. Summary attributes sit beside ``upstream``: ``upstream_products``, the
distinct ``product_id`` values in order of use; ``upstream_collections``, the distinct SMAST
collection names in order of use; ``upstream_modified_utc``, the [first, last] time SMAST wrote the
files read; and ``upstream_retrieved_utc``, the [first, last] retrieval time over all entries.
Stores built before the archive existed have none of them, and stores built before the file
names and dates were recorded lack ``collection``, ``file``, ``modified_utc`` and their two
summaries.

At most ``FORCINGKIT_DAP_MAX_CONCURRENT`` data requests (default 4) go to SMAST at once from one
process, over all builds the job queue runs together.

Stores built from other stores
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A store's id hashes the exact request, so a window or box that differs from every earlier request
used to be built from SMAST in full. The service now builds each store hour by hour from two
sources (``forcingkit.store_reuse``): an hour that finished NECOFS stores in the cache cover on the
whole request grid is copied from them, and only the remaining hours are read upstream, in runs of
consecutive hours. A request inside one store's box and window reads nothing upstream, neither
SMAST nor the upstream archive; a request that overlaps a store by half reads the other half. Each
store built this way is a source for later requests, and every caller still receives exactly the
bounds it asked for, under the id its request hashes to.

A store is a source when the NECOFS donor wrote it under ``z-v3`` with ``w``, with the same
``vertical_spacing_m`` and ``z_bands``, and when its grid points coincide with the request's
(within 1e-6 degree). ``include_tides``, ``tidal_model`` and ``sponge_cells`` do not change the
records and are not compared; ``pad_cells`` shifts the grid by whole cells and is not compared
either. The parent grid runs every 0.002 degree from the box's corner minus the pad, so boxes
whose corners differ by whole cells share points: callers that snap boxes to a multiple of 0.002
degree (0.05 degree, for example) get reuse, and other boxes are built from SMAST as before.

Records are interpolated point by point from the mesh, so a grid point holds the same values in
any box that contains it, to float32 rounding. z levels are counted from the surface, and only
their number depends on the deepest point in the box: a store's levels are computed from its own
``h``, levels a source lacks lie below the sea floor in that source's box (NaN), and levels it has
beyond the store's are dropped. Several stores can cover one hour together (two adjacent boxes);
an hour that stores cover only in part is read upstream in full, since an upstream read costs
about the same for part of a box. An hour within 72 hours of a source's build may have come from
that day's rolling forecast and is reused only on the same UTC day; older hours came from the
archive products and are always reused.

A store built this way records ``derived_from`` (JSON: id, version and hours copied for each
source), ``upstream_hours`` and ``copied_hours``; its ``upstream`` attribute lists the files read
for it and the files its sources cite. Its STAC Item adds ``forcingkit:derived_from`` (source ids)
and ``forcingkit:upstream_hours``, and the synchronous route reports ``"status": "derived"`` when
no hour was read upstream. ``cache_bust`` never reads another store. A source that cannot be read
as indexed (removed or rewritten during the build) abandons the derived build for a full one; an
upstream failure is an error, as in a full build. ``FORCINGKIT_REUSE_STORES=0`` turns the layer
off. The same layer serves HRRR atmosphere (:doc:`atmospheric_forcing`) and NWPS waves
(:doc:`waves`), each with its own rule for which stored hours equal a new read.

Output: the ``z-v3`` parent store
---------------------------------

.. list-table::
   :header-rows: 1
   :widths: 14 22 18 46

   * - Name
     - Dimensions
     - Units
     - Meaning
   * - ``u``, ``v``
     - (time, z, lat, lon)
     - m s-1
     - Eastward and northward velocity.
   * - ``w``
     - (time, z, lat, lon)
     - m s-1
     - Upward velocity in z (FVCOM's ``ww``, not the sigma velocity omega). NaN where the file
       has no ``ww``. Added within ``z-v3``: a NECOFS store cached before it is rebuilt on its
       next request. The store's ``w_source`` is ``"model"``; HYCOM's ``w`` is computed from
       continuity instead (see :doc:`fetchers`).
   * - ``temp``
     - (time, z, lat, lon)
     - degree_Celsius
     - Sea water temperature.
   * - ``salt``
     - (time, z, lat, lon)
     - 1e-3
     - Practical salinity.
   * - ``zeta``
     - (time, lat, lon)
     - m
     - Sea surface height (FVCOM's ``zeta``).
   * - ``h``
     - (lat, lon)
     - m
     - Sea floor depth, positive down.
   * - ``mask``
     - (lat, lon)
     - 1
     - 1 where NECOFS has ocean, 0 on land or outside the mesh.
   * - ``lon``, ``lat``
     - 1D
     - degrees
     - Regular axes, full (Float64) precision.
   * - ``z``, ``z_face``
     - 1D
     - m, positive up
     - Level centres and faces, bottom to top, full precision.

Records are Float32, one Zarr chunk per hour. ``time`` is encoded as seconds since the first
record. Store attributes record ``schema = "z-v3"``, ``complete = true``, ``records``,
``requested_bbox``, ``pad_cells``, ``vertical_spacing_m``, ``z_bands`` (when the request set
them, as JSON pairs), ``duration_hours``, ``sponge_cells`` and ``source``. Before publishing, the writer checks that the record count equals
``duration_hours`` and that the records are hourly and contiguous. Records are written to a
partial store beside the final path, which is renamed into place only when complete, so a reader
never sees a store still being written.

API usage
---------

A box in central Long Island Sound, outside the NYOFS and DBOFS domains, so NECOFS ranks first:

.. code-block:: bash

   curl -s -X POST http://localhost:9598/api/v1/obc \
     -H 'Content-Type: application/json' \
     -d '{"bbox": {"min_lon": -73.20, "min_lat": 40.95, "max_lon": -73.00, "max_lat": 41.10},
          "start_date": "2026-09-26T00:00:00Z", "duration_hours": 24,
          "pad_cells": 3, "vertical_spacing_m": 2.0}'

Fields of the request that shape a NECOFS store:

.. list-table::
   :header-rows: 1
   :widths: 24 12 64

   * - Field
     - Default
     - Effect
   * - ``bbox``
     - required
     - The child domain; the store covers it plus ``pad_cells`` on every side.
   * - ``start_date``, ``duration_hours``
     - required
     - First record and number of hourly records.
   * - ``pad_cells``
     - 3
     - Donor cells (0.002 degree each) added beyond the box on every side.
   * - ``vertical_spacing_m``
     - 2.0
     - Spacing of the fixed z levels, or below the last band when ``z_bands`` is set.
   * - ``z_bands``
     - none
     - ``[spacing_m, down_to_m]`` pairs from the surface down (`Near-surface levels`_).
   * - ``allow_donor_fallback``
     - true
     - When false, a NECOFS failure is an error rather than a hand-off to the next donor.
   * - ``cache_bust``
     - false
     - Rebuild the store even if a complete one exists.

From Python, either stream records yourself or assemble them in memory:

.. code-block:: python

   from forcingkit.fetchers.necofs import iter_parent, fetch_necofs_boundary_conditions

   bbox = [-73.20, 40.95, -73.00, 41.10]
   for item in iter_parent("2026-09-26T00:00:00Z", 24, bbox):
       if item[0] == "static":
           static = item[1]              # lon, lat, z, z_face, h, mask, attrs
       else:
           _, t, record = item           # record: u, v, w, temp, salt, zeta as numpy arrays

   ds = fetch_necofs_boundary_conditions("2026-09-26T00:00:00Z", 24, bbox)

Full-depth subset on the native mesh
------------------------------------

For work that needs FVCOM's own geometry rather than a regular grid (3D rendering of the sigma
prisms, particle tracking with FVCOM's own interpolation, comparisons element by element),
``volume(bbox, start, end)`` returns every sigma layer for the elements whose centroids lie in
the box, with no regridding and no vertical conversion. ``read_volume(bbox, start_time, hours,
dap_url=None)`` does the same for one file.

.. code-block:: python

   from forcingkit.fetchers.necofs import volume

   bbox = [-72.22, 41.10, -71.75, 41.395]  # Fishers Island and The Race, with a margin
   vol = volume(bbox, "2026-04-02T00Z", "2026-04-04T00Z")  # 49 hourly records

.. list-table::
   :header-rows: 1
   :widths: 22 26 52

   * - Name
     - Dimensions
     - Meaning
   * - ``u``, ``v``, ``ww``
     - (time, siglay, element)
     - Velocities at element layer centres, m s-1. ``ww`` is the vertical velocity in z, which
       FVCOM derives from the sigma-coordinate velocity omega; omega itself is not archived.
   * - ``temp``, ``salinity``
     - (time, siglay, node)
     - At node layer centres.
   * - ``zeta``; ``h``
     - (time, node); (node)
     - Surface elevation; depth below the geoid, positive down.
   * - ``siglay``, ``siglev``
     - (siglay, node), (siglev, node)
     - Sigma at layer centres and interfaces, surface first. The depth of a layer centre is
       :math:`\sigma (h + \zeta) + \zeta`.
   * - ``x``, ``y``; ``xc``, ``yc``
     - (node); (element)
     - The model's own Cartesian coordinates in metres, NAD83 / Maine West (EPSG:26984).
   * - ``node_lon``, ``node_lat``; ``lonc``, ``latc``
     - (node); (element)
     - Degrees.
   * - ``triangles``
     - (element, vertex)
     - Zero-based indices into the returned nodes.
   * - ``neighbours``
     - (element, vertex)
     - The element across the edge opposite each vertex (FVCOM's ``NBE`` order), as an index into
       the returned elements; ``NO_NEIGHBOUR`` (-1) on the mesh boundary, ``OUTSIDE_SUBSET`` (-2)
       where the neighbour exists but was not selected.
   * - ``on_boundary``
     - (node)
     - The node lies on the mesh boundary (coast or open boundary).
   * - ``element_id``, ``node_id``
     - (element); (node)
     - Indices in the full mesh.

Reading less
~~~~~~~~~~~~

By default every layer of every field comes back. Three optional arguments, to ``read_volume``
and ``volume`` alike, read only part of it, which matters for wide areas: all 45 layers of the six
fields over Long Island Sound (16,010 elements) are about 300 MB a day.

``variables``
   The time-varying fields to read, among ``VOLUME_FIELDS`` (``u``, ``v``, ``ww``, ``temp``,
   ``salinity``, ``zeta``). The static fields and coordinates always come.
``layers``
   Zero-based sigma layer indices, surface first; negative ones count from the bottom, so
   ``[0, -1]`` is the surface and the bottom layer. The layered fields and ``siglay`` hold those
   layers only, sorted, with their model indices in a ``layer`` coordinate; ``siglev`` keeps every interface,
   so layer ``k``'s interfaces are ``siglev[k]`` and ``siglev[k + 1]``. Adjacent layers are read
   in one hyperslab.
``elements``
   Zero-based element indices in the full mesh (as ``element_id`` returns them), read in place of
   the elements of ``bbox``, which may then be ``None``: for a line through the mesh or another
   scattered set, where a box around it would read far more.

.. code-block:: python

   # The surface and the bottom of the whole Sound, with the surface elevation: about 7 MB a day.
   sound = volume([-73.9, 40.45, -71.8, 41.45], "2026-11-01T00Z", "2026-11-02T00Z",
                  variables=["u", "v", "zeta"], layers=[0, -1])

The archive does not carry FVCOM's edge-neighbour table, so ``neighbours`` and ``on_boundary`` are
rebuilt from ``nv`` over the **whole** mesh (``forcingkit.mesh_frames.element_neighbours``): on
the subset alone, every element along the subset's edge would look like a coastal element.

Every requested hour must be found, and every archive file must select the same elements;
otherwise ``volume`` raises. Results are cached as Zarr under
``$FORCINGKIT_CACHE_DIR/necofs/volume/``, keyed by the schema (``volume-v1``), the box and the
window, and by the selection when there is one: a whole volume keeps the key it had before
selections existed, and a selection never shares a key with a whole volume. Hyperslabs are fetched with ``FORCINGKIT_MAX_WORKERS`` threads. Even so, the 48 hours
above (2,831 elements, 1,829 nodes, 45 layers, about 110 MB) took about five minutes from SMAST
on 2026-10-22, almost all of it server round trips, and 0.1 s from the cache. A volume of every
layer from an archive file reads through the upstream archive (`Upstream reads and the upstream archive`_),
so a new box or window reuses the columns an earlier one read; a ``layers`` selection reads its
layers from the server.

The service's volume job
~~~~~~~~~~~~~~~~~~~~~~~~

``POST /api/v1/jobs/volume`` queues the same read for a client that does not import forcingkit
(``Client.volume`` in :doc:`client`)::

   {"bbox": {"min_lon": -72.2, "min_lat": 41.15, "max_lon": -71.9, "max_lat": 41.35},
    "start_time": "2026-04-02T00:00:00", "hours": 48,
    "variables": ["u", "v", "zeta"], "layers": null}

``variables`` defaults to ``u``, ``v`` and ``zeta`` (the velocities and the free surface, about a
third of all six fields), ``layers`` to every layer; ``hours`` runs from 1 to 240 from a
``start_time`` on the hour. The result is a STAC Item whose ``zarr`` asset is the ``volume-v1``
store, one hourly record per chunk, so a reader fetches only the hours it uses. The store is
the job's own cache, keyed by the schema, the box, the window and the selection; a window that
ends less than 72 hours before the request, or later, may read the rolling forecast (issued
daily), so its key also carries the request's UTC date and a request on a later day builds a
fresh store.

Finding a box's elements needs the whole mesh: the node and element coordinates (``lon``,
``lat``, ``x``, ``y``, ``lonc``, ``latc``, ``xc``, ``yc``) and ``nv``, about 14 MB for GOM7,
with the edge-neighbour table built from them. ``read_surface``, ``read_volume`` and ``volume``
keep this once per mesh under ``$FORCINGKIT_CACHE_DIR/necofs/mesh/``, so an open of a remote file
reads only a few values from each end of ``nv``, ``lon`` and ``lonc`` (to check the mesh) and
then the requested data. The key is the file family (rolling forecast or daily archive), the node
and element counts and those end values: a new or renumbered mesh misses the cache, is read in
full and is logged as a warning. Entries are written under a temporary name and renamed, so
concurrent builds are safe, and an entry that cannot be read is read from the server again.
Results are the same values with or without the cache. Local files are not cached.

Every request to SMAST names the package in its User-Agent, as the other fetchers' requests do.

Waves
~~~~~

``read_waves(bbox, start_time, hours, variables=("hs", "wdir", "tpeak"))`` reads SMAST's rolling wave forecast
(``NECOFS_WAVE_FORECAST.nc``) on the GOM7 mesh's own nodes, for the triangles whose three nodes lie in the box. It
returns each variable by time and node, with the nodes' coordinates and the triangles, so a map can draw each node's
median dual cell, the area a node-centred wave model holds a value over. Nothing is regridded.

Facts read from the file on 2026-11-25:

- 207,081 nodes and 371,290 triangles, the GOM7 mesh; hourly, 193 hours (from about 3 days back to about 4 days
  ahead). Its ``lon`` and ``lat`` are filled even while the current forecast's are zero (from 2026-11-20).
- Variables: ``hs``, ``wdir``, ``tpeak``, ``fp``, ``wlen``, and the wind at elements. The file labels ``hs``
  "meters s-1" and calls ``tpeak`` the "mean period T0m1"; ``read_waves`` returns ``hs`` in metres and describes
  ``tpeak`` as the mean period it is. The direction convention (coming from or going to) is not stated.
- The file's title and history name WAVEWATCH III (``ww3_gom6``), not FVCOM-SWAVE; the file does not say which.
- No wave history was found under ``Forecasts/NECOFS_ARCHIVES``, so only the forecast's own window can be read.
- The Sound's map box (74.4 to 71.4 W, 40.3 to 41.7 N) holds 18,319 nodes in 29,168 triangles; three variables over
  116 hours took about 40 s from SMAST, most of it opening the file and reading the mesh.

Hours are read in hyperslabs of ``WAVE_READ_HOURS`` (24) by contiguous node runs, which bounds memory.

The wave file carries no depth. ``read_waves(..., depth=True)`` adds the still-water depth ``h`` (node) at the same
nodes, read from the GOM7 ocean forecast (``NECOFS_GOM7_FORECAST.nc``, or ``depth_url``), which holds the same
207,081 nodes in the same order (coordinates equal by index to within 1e-5 degrees, checked on 2026-12-17; the read
refuses files whose nodes differ by more than 1e-4 degrees). The depth is static, so any ocean file on the mesh
serves, and wave models of this kind use it to shoal and break the waves they report.

Wetting and drying
~~~~~~~~~~~~~~~~~~

GOM7 runs with FVCOM's wet/dry treatment, although no file attribute says so and the wet/dry
masks are not archived. The data show it: the total depth :math:`h + \zeta` never falls below
0.200 m, thousands of nodes sit exactly at that floor at low water (5,641 in the record of
2026-04-02 12:00 UTC), and 99 % of the elements whose three nodes are at the floor carry exactly
zero ``u``, ``v`` and ``ww``. Treat an element as dry when all three of its nodes are at the floor.

Notes and limits
----------------

- **Archive gaps.** See the list above. A request that touches a missing day fails; with
  fallback allowed, the dispatcher then tries :doc:`hycom`, which covers every NECOFS-era date
  but at 1/12 degree and in the legacy output layout.
- **Probe timeout.** If SMAST is slow to answer the 5 s probe, the fetcher opens the rolling
  forecast for that hour and, for anything older than the forecast, fails. Retrying usually
  succeeds.
- **Plain HTTP.** The SMAST server is reached over plain HTTP on port 8080.
- **Element fields across narrow land.** ``u`` and ``v`` are interpolated over a triangulation
  of the element centroids, which is not bounded by the coastline, and then masked to the wet
  points. A wet point beside a narrow strip of land (a breakwater, a thin spit) can therefore take
  part of its velocity from centroids on the far side. Scalars do not have this problem, since
  they are interpolated within the mesh elements themselves.

Near-surface levels
-------------------

Uniform levels sample each sigma profile at their centres and draw straight lines between them,
holding the top centre's value up to the surface. NECOFS's top layers are 1 to 2 m thick on the
shelf, and in summer stratification its velocity at 1 m differs from that at 5 m by a median
15 cm/s, so coarse uniform levels lose that shear. Compared on 2026-12-04 with NECOFS's own sigma
profiles at the same points and hours (August 2022 and 2025, south of Georges Bank and the shelf
break), 10 m levels differed by a median 6.0 cm/s (p95 20 cm/s) in the top 25 m, and the
horizontal regrid by 0.2 cm/s at every depth. Uniform 2 m levels remove it, but a box reaching 2,000 m then
needs 1,000 levels.

``z_bands`` keeps the levels fine where the shear is and coarse below it: each
``[spacing_m, down_to_m]`` pair sets the spacing from the previous band's bottom (the surface for
the first) to ``down_to_m``, and ``vertical_spacing_m`` continues below the last band. Spacings
must be positive, the bands must deepen, and each band must hold a whole number of its levels, so
the faces fall on the band edges; anything else is a 400. Bands below the deepest bed add no
levels. For example ``[[1, 10], [2, 60], [5, 150], [10, 300]]`` with ``vertical_spacing_m`` 25
gives 130 levels for a box reaching 1,835 m (183 at a uniform 10 m), and the same comparison
gave a p95 at or under 1 cm/s in every depth band. Requests without ``z_bands`` keep their
store ids; bands add ``_zb`` and the pairs to the id. The store layout is unchanged, since
``z`` and ``z_face`` describe any levels, so readers need no change.

Tests
-----

``tests/unit/test_necofs_parent.py`` covers the z levels (uniform and banded, and the refusal of
malformed bands), the sigma-to-z interpolation (linear
profiles reproduced, surface on top, NaN below the bed and on land, never zero), the choice of
history file for each hour, the barycentric weights against SciPy's ``LinearNDInterpolator``, the
mesh interpolation leaving land between elements NaN, the masking of element fields, the schema
tag, and the passing of donor options through the dispatcher.

.. code-block:: bash

   uv run pytest tests/unit/test_necofs_parent.py -v

``tests/unit/test_store_reuse.py`` covers stores built from other stores, against a fake donor
that records what it is asked for: a contained request reading nothing upstream, overlaps in time,
a smaller box running past a store's end, and a gap between stores reading only the missing hours,
two adjacent boxes with different z counts covering a request together, each equal to a build
from upstream alone; a box containing a store's box or crossing its edges read in full; stores
that differ in grid, spacing or bands, unfinished stores and stores without ``w`` refused; ``cache_bust``, the switch and the forecast rule; a failing source falling
back to a full build and an upstream failure raising. The same file covers HRRR and NWPS stores.

``tests/unit/test_necofs_volume.py`` covers the full-depth subset on a synthetic FVCOM file:
every value lands on its own element, node, layer and hour; neighbours are mutual, and the
subset's edge is never mistaken for the coast; boundary nodes; windows assembled across
archive files (the midnight record in its own day's file); a missing hour raising; and the
cache. ``tests/unit/test_necofs_mesh_cache.py`` covers the mesh cache: the same subset from a
local file, a remote one read cold and one read from the cache; a renumbered mesh and the forecast
kept apart; a damaged entry read again; concurrent builds; and the User-Agent.
``tests/integration/test_necofs_volume_live.py`` reads three hours across a file boundary from
SMAST.

References
----------

Citations
~~~~~~~~~

- Chen, C., H. Liu and R. C. Beardsley (2003). An unstructured grid, finite-volume,
  three-dimensional, primitive equations ocean model: application to coastal ocean and
  estuaries. *Journal of Atmospheric and Oceanic Technology*, 20(1), 159-186.
  `doi:10.1175/1520-0426(2003)020<0159:AUGFVT>2.0.CO;2
  <https://doi.org/10.1175/1520-0426(2003)020%3C0159:AUGFVT%3E2.0.CO;2>`__
- Beardsley, R. C., C. Chen and Q. Xu (2013). Coastal flooding in Scituate (MA): A FVCOM study
  of the 27 December 2010 nor'easter. *Journal of Geophysical Research: Oceans*, 118(11),
  6030-6045. `doi:10.1002/2013JC008862 <https://doi.org/10.1002/2013JC008862>`__ (an application
  of the NECOFS system to a coastal storm)

Institutions and data services
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- `UMass Dartmouth SMAST <https://www.umassd.edu/smast/>`__: `FVCOM
  <https://fvcom.smast.umassd.edu/>`__, `NECOFS <https://fvcom.smast.umassd.edu/?p=20>`__,
  `THREDDS catalogue
  <http://www.smast.umassd.edu:8080/thredds/catalog/models/fvcom/NECOFS/catalog.html>`__
- `Woods Hole Oceanographic Institution <https://www.whoi.edu/>`__
- `NERACOOS <https://neracoos.org/>`__
