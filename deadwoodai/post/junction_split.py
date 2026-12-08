"""Optional topology-first splitting of connected CNN log candidates.

Split the medial graph at junctions and sharp turns before applying shape gates.
Collinear arms retain a common track identifier. Polygon chambers meet at branch
entrances: every foreground pixel has one owner and no junction area is duplicated.
"""
from __future__ import annotations

import math
from collections import defaultdict

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize, shapes
from rasterio.windows import Window, from_bounds
from scipy import ndimage as ndi
from affine import Affine
from shapely import affinity
from shapely.geometry import LineString, Point, shape
from shapely.geometry.polygon import orient
from shapely.ops import unary_union, split as split_geometry


def _thinning_luts():
    tables = []
    for iteration in (0, 1):
        table = np.zeros(256, dtype=bool)
        for code in range(256):
            p = [(code >> bit) & 1 for bit in range(8)]  # N, NE, E, SE, S, SW, W, NW
            count = sum(p)
            transitions = sum(p[k] == 0 and p[(k+1) % 8] == 1 for k in range(8))
            a = p[0]*p[2]*(p[4] if iteration == 0 else p[6])
            b = p[4]*p[6]*(p[2] if iteration == 0 else p[0])
            table[code] = 2 <= count <= 6 and transitions == 1 and a == b == 0
        tables.append(table)
    return tables


_LUTS = _thinning_luts()
_CODE = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], dtype=np.uint16)


def thin(mask):
    """Zhang-Suen thinning, using NumPy/SciPy without a new dependency."""
    image = np.pad(mask.astype("uint8"), 1)
    for _ in range(max(image.shape)):
        changed = False
        for table in _LUTS:
            code = ndi.correlate(image, _CODE, output=np.uint16, mode="constant", cval=0)
            remove = (image > 0) & table[code]
            changed |= bool(remove.any())
            image[remove] = 0
        if not changed:
            return image[1:-1, 1:-1].astype(bool)
    raise ValueError("thinning_did_not_converge")


def _length(points):
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()) if len(points) > 1 else 0.


def _graph(skeleton):
    points = np.argwhere(skeleton)
    lookup = {tuple(point): i for i, point in enumerate(points)}
    adjacency = [[] for _ in points]
    for i, (row, col) in enumerate(points):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if not (dr or dc):
                    continue
                other = lookup.get((row+dr, col+dc))
                if other is None:
                    continue
                # Avoid triangle junctions caused only by diagonal corner links.
                if dr and dc and ((row+dr, col) in lookup or (row, col+dc) in lookup):
                    continue
                adjacency[i].append(other)
    degree = np.asarray([len(neighbours) for neighbours in adjacency])
    node_for, nodes = {}, []
    for first in np.flatnonzero(degree >= 3):
        if int(first) in node_for:
            continue
        cluster, stack = [], [int(first)]
        node_id = len(nodes)
        node_for[int(first)] = node_id
        while stack:
            current = stack.pop()
            cluster.append(current)
            for other in adjacency[current]:
                if degree[other] >= 3 and other not in node_for:
                    node_for[other] = node_id
                    stack.append(other)
        nodes.append(cluster)
    junction_count = len(nodes)
    for index in np.flatnonzero(degree <= 1):
        node_for[int(index)] = len(nodes)
        nodes.append([int(index)])
    representatives = []
    for cluster in nodes:
        coordinates = points[cluster]
        representatives.append(coordinates[np.argmin(np.linalg.norm(coordinates-coordinates.mean(0), axis=1))])
    edges, seen = [], set()
    for node_id, cluster in enumerate(nodes):
        for start in cluster:
            for following in adjacency[start]:
                key = tuple(sorted((start, following)))
                if key in seen or node_for.get(following) == node_id:
                    continue
                previous, current = start, following
                path = [representatives[node_id], points[start]]
                while True:
                    seen.add(tuple(sorted((previous, current))))
                    path.append(points[current])
                    if current in node_for:
                        end = node_for[current]
                        path.append(representatives[end])
                        coordinates = np.asarray(path, dtype=float)
                        coordinates = coordinates[np.r_[True, np.any(np.diff(coordinates, axis=0) != 0, axis=1)]]
                        edges.append(dict(a=node_id, b=end, points=coordinates))
                        break
                    onward = [other for other in adjacency[current] if other != previous]
                    if len(onward) != 1:
                        break
                    previous, current = current, onward[0]
                    if tuple(sorted((previous, current))) in seen:
                        break
    return edges, representatives, junction_count


def _outward(edge, node, lookahead):
    path = edge["points"] if edge["a"] == node else edge["points"][::-1]
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    target = min(lookahead, distance[-1])
    point = np.asarray([np.interp(target, distance, path[:, axis]) for axis in (0, 1)])
    vector = point-path[0]
    return vector/max(float(np.linalg.norm(vector)), 1e-9)


def _tracks(edges, representatives, *, angle, lookahead, min_spur, thickness=None,min_arm_widths=1.5):
    incident = defaultdict(list)
    for index, edge in enumerate(edges):
        incident[edge["a"]].append(index)
        incident[edge["b"]].append(index)
    active=set()
    for index,edge in enumerate(edges):
        terminal=min(len(incident[edge["a"]]),len(incident[edge["b"]]))==1
        minimum=min_spur
        if terminal and thickness is not None:
            samples=np.rint(edge["points"]).astype(int)
            # Frayed ends and boundary nibbles are not a second log chamber.
            # Prune the topology guide only: all foreground remains in outputs.
            half=max(.5,float(np.percentile(thickness[samples[:,0],samples[:,1]],35))-.5)
            minimum=max(minimum,2*min_arm_widths*half)
        if _length(edge["points"])>=minimum or not terminal:
            active.add(index)
    pairs = {}
    for node, candidates in incident.items():
        candidates = sorted(set(candidates) & active)
        choices = []
        for position, first in enumerate(candidates):
            for second in candidates[position+1:]:
                cosine = float(np.clip(np.dot(_outward(edges[first], node, lookahead),
                                               _outward(edges[second], node, lookahead)), -1, 1))
                departure = 180-math.degrees(math.acos(cosine))
                if departure <= angle:
                    choices.append((departure, first, second))
        used = set()
        for _, first, second in sorted(choices):
            if first not in used and second not in used:
                pairs[node, first], pairs[node, second] = second, first
                used.update((first, second))
    visited, result = set(), []
    # Start at unpaired ends, then handle any remaining closed continuation.
    starts = [(i, node) for i in sorted(active) for node in (edges[i]["a"], edges[i]["b"])
              if (node, i) not in pairs]
    starts.extend((i, edges[i]["a"]) for i in sorted(active))
    for first, node in starts:
        if first in visited:
            continue
        paths, current = [], first
        while current not in visited:
            visited.add(current)
            edge = edges[current]
            oriented = edge["points"] if edge["a"] == node else edge["points"][::-1]
            paths.extend(oriented if not paths else oriented[1:])
            node = edge["b"] if edge["a"] == node else edge["a"]
            following = pairs.get((node, current))
            if following is None:
                break
            current = following
        if len(paths) >= 2:
            result.append(np.asarray(paths))
    return result


def _split_bends(path, *, angle, lookahead, min_piece):
    if len(path) < 3 or _length(path) < 2*min_piece:
        return [path], []
    smooth = ndi.gaussian_filter1d(path, 1., axis=0, mode="nearest")
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(smooth, axis=0), axis=1))]
    candidates = []
    for index in range(1, len(path)-1):
        here = distance[index]
        if here < max(min_piece, lookahead) or distance[-1]-here < max(min_piece, lookahead):
            continue
        before = np.asarray([np.interp(here-lookahead, distance, smooth[:, axis]) for axis in (0,1)])
        after = np.asarray([np.interp(here+lookahead, distance, smooth[:, axis]) for axis in (0,1)])
        incoming, outgoing = smooth[index]-before, after-smooth[index]
        cosine = np.dot(incoming, outgoing)/max(np.linalg.norm(incoming)*np.linalg.norm(outgoing), 1e-9)
        turn = math.degrees(math.acos(float(np.clip(cosine, -1, 1))))
        if turn >= angle:
            candidates.append((turn, index))
    cuts = []
    for _, index in sorted(candidates, reverse=True):
        if all(abs(distance[index]-distance[other]) >= max(2*lookahead, min_piece) for other in cuts):
            cuts.append(index)
    cuts.sort()
    bounds = [0, *cuts, len(path)-1]
    return [path[a:b+1] for a,b in zip(bounds[:-1], bounds[1:]) if b > a], [path[i] for i in cuts]


def _neck_partition(polygon, paths, core_points, thickness, lookahead,min_arm_widths=1.5):
    """Cut across a branch's narrow entrance, using axes only as direction guides.

    Work in local pixel coordinates (x=column, y=row). A cross-section must
    reach both polygon walls, lie beyond the continuing trunk, and have a width
    consistent with the departing arm. Cutting the polygon at those sections
    creates exclusive chambers without along-axis Voronoi/flood boundaries.
    """
    axes = [LineString(path[:,::-1]+.5) for path in paths]
    cut_lines = []
    diagonal = math.hypot(polygon.bounds[2]-polygon.bounds[0],polygon.bounds[3]-polygon.bounds[1])+2

    def line_parts(geometry):
        if geometry.geom_type == "LineString":
            return [geometry] if geometry.length > 1e-8 else []
        return [line for part in getattr(geometry,"geoms",[]) for line in line_parts(part)]

    # Stable reflex corners indicate chamber mouths. Raster staircase corners
    # are suppressed on this guide, while cuts still operate on exact geometry.
    corners=[]
    for component in ([polygon] if polygon.geom_type=="Polygon" else getattr(polygon,"geoms",[])):
        if component.geom_type!="Polygon":
            continue
        guide=orient(component.simplify(.7,preserve_topology=True),sign=1.)
        vertices=np.asarray(guide.exterior.coords)[:-1,:2]
        for k,vertex in enumerate(vertices):
            a,b=vertex-vertices[k-1],vertices[(k+1)%len(vertices)]-vertex
            if np.cross(a,b)<-.15*np.linalg.norm(a)*np.linalg.norm(b):
                corners.append(vertex)

    def extended(section):
        coordinates=np.asarray(section.coords)[:,:2]
        direction=coordinates[-1]-coordinates[0]
        direction/=np.linalg.norm(direction)
        return LineString([coordinates[0]-direction*.02,coordinates[-1]+direction*.02])

    def valid_cut(section,owner_axis,arm_axis,branch_half):
        if section.length<.5 or section.length>max(2*branch_half+1.5,3*branch_half):
            return False
        if section.difference(polygon.buffer(1e-7)).length>1e-6:
            return False
        cut=extended(section)
        # A chamber boundary must never cross the continuing stem's centerline.
        if cut.distance(owner_axis)<.15:
            return False
        division=[p for p in split_geometry(polygon,cut).geoms if p.geom_type=="Polygon" and p.area>1e-9]
        if len(division)<2:
            return False
        position=arm_axis.project(section.interpolate(.5,normalized=True))
        far=arm_axis.interpolate(min(arm_axis.length-.1,position+max(lookahead,2*branch_half)))
        child=next((p for p in division if p.buffer(1e-7).covers(far)),None)
        if child is None or child.area<max(1.,2*branch_half*branch_half):
            return False
        # If the departing side also contains most of the continuing track,
        # this is an end-cap cut or a cut into an unrelated chamber.
        return owner_axis.intersection(child).length < .5*owner_axis.intersection(polygon).length

    def mouth_cut(arm_axis,owner_axis,branch_half,radius):
        origin=np.asarray(arm_axis.coords[0])
        limit=min(arm_axis.length*.75,max(3*lookahead,6*radius))
        local=[v for v in corners if np.linalg.norm(v-origin)<=limit+2*branch_half
               and arm_axis.distance(Point(v))<=max(2.,2*branch_half)]
        candidates=[]
        # Prefer a separator joining the two opposing concave mouth corners.
        for i,a in enumerate(local):
            for b in local[i+1:]:
                section=LineString([a,b])
                midpoint=section.interpolate(.5,normalized=True)
                position=arm_axis.project(midpoint)
                if not .25<position<limit or arm_axis.distance(midpoint)>max(1.,branch_half):
                    continue
                before=arm_axis.interpolate(max(0.,position-max(2.,branch_half)))
                after=arm_axis.interpolate(min(arm_axis.length,position+max(2.,branch_half)))
                tangent=np.array([after.x-before.x,after.y-before.y])
                direction=b-a
                if abs(np.dot(direction,tangent))>.85*np.linalg.norm(direction)*np.linalg.norm(tangent):
                    continue
                candidates.append((0,position,section.length,section))
        # Elbows and forks can have only one concave corner. Take a transverse
        # section just on its departing side, not a cut along a medial axis.
        for vertex in local:
            position=arm_axis.project(Point(vertex))
            if not .25<position<limit:
                continue
            before=arm_axis.interpolate(max(0.,position-max(2.,branch_half)))
            after=arm_axis.interpolate(min(arm_axis.length,position+max(2.,branch_half)))
            tangent=np.array([after.x-before.x,after.y-before.y])
            norm=np.linalg.norm(tangent)
            if norm<1e-8:
                continue
            tangent/=norm;normal=np.array([-tangent[1],tangent[0]])
            point=vertex+tangent*.03
            probe=LineString([point-normal*diagonal,point+normal*diagonal])
            for section in line_parts(probe.intersection(polygon)):
                if section.distance(arm_axis)<1e-7 and section.distance(Point(vertex))<.05:
                    candidates.append((1,position,section.length,section))
        for _,_,_,section in sorted(candidates,key=lambda v:v[:3]):
            if valid_cut(section,owner_axis,arm_axis,branch_half):
                return extended(section)
        return None

    for core in core_points:
        core = np.asarray(core,dtype=float)
        rr,cc = np.rint(core).astype(int)
        radius = float(thickness[rr,cc])
        incident=[]
        for index,path in enumerate(paths):
            separation=np.linalg.norm(path-core,axis=1)
            closest=int(np.argmin(separation))
            if separation[closest] > max(2.,.5*radius):
                continue
            distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
            before,after=distance[closest],distance[-1]-distance[closest]
            rank=(min(before,after)>max(2.,radius*.75),min(before,after),distance[-1],-index)
            separation_along=np.abs(distance-distance[closest])
            away=(separation_along >= 1.5*radius)&(separation_along<=max(4*lookahead,6*radius))
            samples=np.rint(path[away] if away.any() else path).astype(int)
            half=max(.5,float(np.percentile(thickness[samples[:,0],samples[:,1]],35))-.5)
            incident.append((rank,index,closest,half))
        if len(incident)<2:
            continue
        _,owner,_,owner_half=max(incident,key=lambda item:item[0])
        for _,index,closest,branch_half in incident:
            if index==owner:
                continue
            path=paths[index]
            arms=(path[closest:],path[:closest+1][::-1])
            for arm in arms:
                if len(arm)<2 or _length(arm)<max(2.,2*min_arm_widths*branch_half):
                    continue
                arm_axis=LineString(arm[:,::-1]+.5)
                selected=mouth_cut(arm_axis,axes[owner],branch_half,radius)
                if selected is not None:
                    cut_lines.append(selected)
                    continue
                limit=min(arm_axis.length-max(1.,branch_half*.5),max(4*lookahead,16*radius))
                if limit<=0:
                    continue
                for distance in np.arange(.5,limit+.001,.5):
                    center=arm_axis.interpolate(float(distance))
                    if axes[owner].distance(center)<=owner_half+.25:
                        continue
                    before=arm_axis.interpolate(max(0.,distance-max(2.,branch_half)))
                    after=arm_axis.interpolate(min(arm_axis.length,distance+max(2.,branch_half)))
                    tangent=np.array([after.x-before.x,after.y-before.y])
                    norm=float(np.linalg.norm(tangent))
                    if norm<1e-8:
                        continue
                    normal=np.array([-tangent[1],tangent[0]])/norm
                    point=np.array([center.x,center.y])
                    probe=LineString([point-normal*diagonal,point+normal*diagonal])
                    sections=[line for line in line_parts(probe.intersection(polygon)) if line.distance(center)<1e-6]
                    if not sections:
                        continue
                    section=min(sections,key=lambda line:line.length)
                    if section.length>max(2*branch_half+1.5,3*branch_half):
                        continue
                    if valid_cut(section,axes[owner],arm_axis,branch_half):
                        cut_lines.append(extended(section))
                        break
    chambers=[polygon]
    accepted=[]
    for cut in cut_lines:
        if any(cut.hausdorff_distance(previous)<.35 for previous in accepted):
            continue
        divided=[]
        for chamber in chambers:
            if not chamber.intersects(cut):
                divided.append(chamber)
                continue
            result=split_geometry(chamber,cut)
            children=[part for part in result.geoms if part.geom_type=="Polygon" and part.area>1e-12]
            divided.extend(children)
        if len(divided)>len(chambers):
            chambers=divided
            accepted.append(cut)
    owners=[]
    for chamber in chambers:
        lengths=[axis.intersection(chamber).length for axis in axes]
        owners.append(int(np.argmax(lengths))+1 if max(lengths,default=0.)>1e-6 else 0)
    return chambers,owners,accepted


def split_mask(mask, *, pixel_size, continuation_angle=25., bend_angle=35.,
               lookahead_m=.5, min_spur_m=.2, min_arm_widths=1.5,source_polygon=None):
    """Return conservative child masks and medial paths; union equals input."""
    if (pixel_size <= 0 or not 0 <= continuation_angle < 90 or not 0 < bend_angle < 180 or
            lookahead_m <= 0 or min_spur_m < 0 or not math.isfinite(min_arm_widths) or min_arm_widths<0):
        raise ValueError("Invalid junction/bend settings")
    mask = mask.astype(bool)
    thickness = ndi.distance_transform_edt(mask)
    skeleton = thin(mask)
    edges, representatives, junction_count = _graph(skeleton)
    tracks = _tracks(edges, representatives, angle=continuation_angle,
                      lookahead=lookahead_m/pixel_size, min_spur=min_spur_m/pixel_size,thickness=thickness,
                      min_arm_widths=min_arm_widths)
    pieces, bend_points = [], []
    for path in tracks:
        samples=np.rint(path).astype(int)
        local_width=max(1.,float(np.percentile(2*thickness[samples[:,0],samples[:,1]]-1,35)))
        divided, bends = _split_bends(path, angle=bend_angle, lookahead=max(lookahead_m/pixel_size,1.5*local_width),
                                      min_piece=max(.5, lookahead_m)/pixel_size)
        pieces.extend(divided)
        bend_points.extend(bends)
    if not pieces:
        return [mask.copy()], [None], dict(junctions=junction_count, bends=0, shared_pixels=0,
                                          track_ids=[0],chamber_polygons=[source_polygon],neck_cuts=[],
                                          track_paths=[],status="unresolved:no_medial_path")
    core_points = [*representatives[:junction_count], *bend_points]
    if source_polygon is None:
        source_polygon=unary_union([shape(mapping).buffer(0) for mapping,_ in
            shapes(mask.astype("uint8"),mask=mask,transform=Affine.identity(),connectivity=8)])
    chambers,owners,neck_cuts=_neck_partition(source_polygon,pieces,core_points,thickness,lookahead_m/pixel_size,
                                            min_arm_widths=min_arm_widths)
    geometry_error=source_polygon.symmetric_difference(unary_union(chambers)).area
    if geometry_error>max(1e-8,source_polygon.area*1e-9):
        raise RuntimeError("Neck cuts changed polygon coverage")
    assignment=rasterize([(geometry,index) for index,geometry in enumerate(chambers,1)],
                         out_shape=mask.shape,transform=Affine.identity(),dtype="int32")
    # A SAM boundary may pass exactly through a pixel center. Affine roundoff
    # can then change rasterization's edge tie, although the vector union is
    # unchanged. Give those original foreground cells a single nearest owner;
    # this affects the diagnostic mask only, never the chamber geometries.
    edge_ties=mask & (assignment==0)
    if edge_ties.any():
        if (assignment>0).any():
            nearest=ndi.distance_transform_edt(assignment==0,return_distances=False,return_indices=True)
            assignment[edge_ties]=assignment[tuple(nearest)][edge_ties]
        else:
            chambers,owners=[source_polygon],[1]
            assignment[mask]=1
    children, child_paths, track_ids = [], [], []
    for index,owner in enumerate(owners,1):
        children.append((assignment==index) & mask)
        child_paths.append(pieces[owner-1] if owner else None)
        track_ids.append(owner)
    union = np.logical_or.reduce(children)
    if not np.array_equal(union, mask):
        raise RuntimeError("Junction partition changed foreground coverage")
    multiplicity = np.zeros(mask.shape, dtype=np.uint16)
    for child in children:
        multiplicity += child
    shared = multiplicity > 1
    if shared.any():
        raise RuntimeError("Chamber partition assigned foreground pixels more than once")
    return children, child_paths, dict(junctions=junction_count, bends=len(bend_points),
                                  shared_pixels=0,boundary_tie_pixels=int(edge_ties.sum()),
                                  track_ids=track_ids,chamber_polygons=chambers,
                                  neck_cuts=neck_cuts,track_paths=pieces,
                                  status="split" if len(children)>1 else
                                  "unresolved:no_safe_neck" if len(pieces)>1 else "unchanged")


def _line_part(geometry):
    if geometry.is_empty:
        return None
    if geometry.geom_type == "LineString":
        return geometry
    lines = [part for part in getattr(geometry, "geoms", []) if part.geom_type == "LineString"]
    return max(lines, key=lambda line:line.length) if lines else None


def split_polygons(frame, raster_path, **settings):
    """Raster-aligned topology split with source IDs and an area audit."""
    parts, axes, audit = [], [], []
    max_pixels = settings.pop("max_window_pixels", 1500000)
    with rasterio.open(raster_path) as src:
        if (frame.crs != src.crs or src.crs is None or not src.crs.is_projected or
                not math.isclose(src.crs.linear_units_factor[1], 1.) or src.transform.b or src.transform.d or
                not math.isclose(abs(src.transform.a), abs(src.transform.e), rel_tol=1e-3)):
            raise ValueError("Junction splitting needs matching projected metre CRS and an unrotated square-pixel raster")
        pixel = abs(src.transform.a)
        for parent, (_, item) in enumerate(frame.iterrows(), 1):
            original = item.geometry
            window0 = from_bounds(*original.bounds, transform=src.transform)
            col, row = math.floor(window0.col_off)-2, math.floor(window0.row_off)-2
            width = math.ceil(window0.col_off+window0.width)-col+2
            height = math.ceil(window0.row_off+window0.height)-row+2
            attributes = item.drop(labels=[frame.geometry.name]).to_dict()
            if width*height > max_pixels:
                part_id = len(parts)+1
                parts.append({**attributes,"split_src":parent,"part_id":part_id,"track_id":0,
                              "split_flag":"review_window","extra_axes":0,"geometry":original})
                audit.append(dict(split_src=parent,status="unresolved:window_limit",parts=1,
                                  input_area=original.area,union_area=original.area,overlap_m2=0.,
                                  junctions=0,bends=0,shared_pixels=0))
                continue
            transform = src.window_transform(Window(col,row,width,height))
            mask = rasterize([(original,1)],out_shape=(height,width),transform=transform,dtype="uint8").astype(bool)
            inverse=~transform
            local_original=affinity.affine_transform(original,
                [inverse.a,inverse.b,inverse.d,inverse.e,inverse.c,inverse.f])
            children, paths, info = split_mask(mask,pixel_size=pixel,source_polygon=local_original,**settings)
            info.pop("track_ids")
            info.pop("chamber_polygons")
            neck_cuts=info.pop("neck_cuts")
            track_paths=info.pop("track_paths")
            to_world=[transform.a,transform.b,transform.d,transform.e,transform.c,transform.f]
            # Apply only the cuts to the exact original world-coordinate polygon.
            # Transforming each chamber back and intersecting it independently
            # with the source can introduce false sliver overlaps at UTM scale.
            world_chambers=[original]
            for local_cut in neck_cuts:
                cut=affinity.affine_transform(local_cut,to_world)
                divided=[]
                for chamber in world_chambers:
                    if chamber.intersects(cut):
                        divided.extend(g for g in split_geometry(chamber,cut).geoms
                                       if g.geom_type=="Polygon" and g.area>0)
                    else:
                        divided.append(chamber)
                world_chambers=divided
            world_paths=[LineString([(transform.c+transform.a*(float(p[1])+.5),
                                      transform.f+transform.e*(float(p[0])+.5)) for p in path])
                         for path in track_paths]
            parent_features = []
            distance = ndi.distance_transform_edt(mask)
            for geometry in world_chambers:
                lengths=[axis.intersection(geometry).length for axis in world_paths]
                track_id=int(np.argmax(lengths))+1 if max(lengths,default=0.)>1e-8 else 0
                path=track_paths[track_id-1] if track_id else None
                polygon_parts = list(geometry.geoms) if geometry.geom_type == "MultiPolygon" else [geometry]
                path_line=world_paths[track_id-1] if track_id else None
                if path is not None:
                    indices = np.rint(path).astype(int)
                    width_est = max(pixel,float(np.median(2*distance[indices[:,0],indices[:,1]]-1))*pixel)
                else:
                    width_est = 0.
                extra_axes=sum(length>max(3*pixel,1.25*width_est)
                               for index,length in enumerate(lengths) if index!=track_id-1)
                split_flag=("review_neck" if info["status"].startswith("unresolved") else
                            "review_multi" if extra_axes else "ok")
                for polygon in polygon_parts:
                    if polygon.is_empty or polygon.geom_type != "Polygon":
                        continue
                    parent_features.append({**attributes,"split_src":parent,"part_id":0,"track_id":track_id,
                                            "split_flag":split_flag,"extra_axes":extra_axes,
                                            "_wid_est":width_est,"geometry":polygon})
            geometries = [feature["geometry"] for feature in parent_features]
            union = unary_union(geometries)
            missing = original.difference(union)
            if not missing.is_empty and missing.area > pixel*pixel*.01:
                # Preserve subpixel leftovers explicitly, never discard them.
                remaining = list(missing.geoms) if missing.geom_type == "MultiPolygon" else [missing]
                for polygon in remaining:
                    if polygon.geom_type == "Polygon" and polygon.area > 0:
                        parent_features.append({**attributes,"split_src":parent,"part_id":0,
                                                "track_id":0,"split_flag":"remainder",
                                                "extra_axes":0,"_wid_est":0.,"geometry":polygon})
            geometries = [feature["geometry"] for feature in parent_features]
            union_area = unary_union(geometries).area
            overlap_area = max(0., sum(geometry.area for geometry in geometries)-union_area)
            overlap_repaired = overlap_area
            if overlap_area > pixel*pixel*.001:
                # Assign any shared sliver to the first chamber, subtracting it
                # from later chambers. This keeps the union unchanged while
                # making the exported polygon parts mutually exclusive.
                repaired_features = []
                occupied = None
                for feature in parent_features:
                    geometry = feature["geometry"]
                    remainder = (geometry.difference(occupied)
                                 if occupied is not None and geometry.intersects(occupied)
                                 else geometry)
                    child_parts = (list(remainder.geoms)
                                   if remainder.geom_type == "MultiPolygon" else [remainder])
                    for child in child_parts:
                        if child.geom_type != "Polygon" or child.is_empty or child.area <= 0:
                            continue
                        repaired = {**feature, "geometry": child}
                        repaired_features.append(repaired)
                        occupied = child if occupied is None else unary_union([occupied, child])
                parent_features = repaired_features
                geometries = [feature["geometry"] for feature in parent_features]
                union_area = unary_union(geometries).area
                overlap_area = max(0., sum(geometry.area for geometry in geometries)-union_area)
            if overlap_area > pixel*pixel*.001:
                raise RuntimeError(f"Chamber polygons still overlap for source {parent}: {overlap_area} m2")
            for feature in parent_features:
                width_est = float(feature.pop("_wid_est", 0.))
                feature["part_id"] = len(parts)+1
                parts.append(feature)
                track_id = int(feature.get("track_id", 0))
                if 0 < track_id <= len(world_paths):
                    line = _line_part(world_paths[track_id-1].intersection(feature["geometry"]))
                    if line is not None and line.length > 0:
                        axes.append(dict(split_src=parent,part_id=feature["part_id"],
                                         track_id=track_id,wid_est=width_est,geometry=line))
            audit.append(dict(split_src=parent,parts=len(geometries),input_area=original.area,
                              union_area=union_area,overlap_m2=overlap_area,
                              overlap_repaired_m2=overlap_repaired,**info))
            if parent == 1 or parent % 500 == 0 or parent == len(frame):
                print(f"Junction splitting {parent}/{len(frame)}",flush=True)
    return (gpd.GeoDataFrame(parts,geometry="geometry",crs=frame.crs),
            gpd.GeoDataFrame(axes,columns=["split_src","part_id","track_id","wid_est","geometry"],crs=frame.crs),audit)


def chamber_interfaces(parts):
    """Shared neck boundaries, separate from the medial centerline network."""
    rows = []
    for parent, group in parts.groupby("split_src"):
        group = group.reset_index(drop=True)
        pairs = group.sindex.query(group.geometry,predicate="intersects")
        for left,right in zip(*pairs):
            if left >= right:
                continue
            boundary = group.geometry.iloc[left].boundary.intersection(group.geometry.iloc[right].boundary)
            stack = [boundary]
            while stack:
                line = stack.pop()
                if line.geom_type == "LineString" and line.length > 1e-7:
                    rows.append(dict(split_src=int(parent),left_part=int(group.part_id.iloc[left]),
                                     right_part=int(group.part_id.iloc[right]),geometry=line))
                else:
                    stack.extend(getattr(line,"geoms",[]))
    return gpd.GeoDataFrame(rows,columns=["split_src","left_part","right_part","geometry"],crs=parts.crs)


def generalize_parts(parts, axes, *, tolerance_m=.1, rebuild=True):
    """Fit each path independently, using a straight line only when it fits."""
    lookup = {int(item.part_id):item for _,item in axes.iterrows()}
    output, lines = parts.copy(), []
    for index,item in parts.iterrows():
        source = lookup.get(int(item.part_id))
        if source is None:
            continue
        polygon = item.geometry
        original = source.geometry
        simplified = _line_part(original.simplify(tolerance_m).intersection(polygon))
        if simplified is None or simplified.length < .9*original.length:
            simplified = _line_part(original.intersection(polygon))
        if simplified is None:
            continue
        chord = LineString([simplified.coords[0],simplified.coords[-1]])
        mode = "curved"
        unresolved=str(item.get("split_flag","ok")).startswith("review")
        if unresolved:
            mode="unresolved"
        if not unresolved and chord.length > 0 and chord.difference(polygon.buffer(1e-9)).length < 1e-6:
            deviation = max(chord.distance(Point(point)) for point in original.coords)
            if deviation <= max(tolerance_m,.25*source.wid_est) and chord.length >= .9*original.length:
                points = np.asarray(chord.coords)
                direction = (points[-1]-points[0])/chord.length
                extended = LineString([points[0]-direction*source.wid_est,points[-1]+direction*source.wid_est])
                fitted = _line_part(extended.intersection(polygon))
                simplified = fitted if fitted is not None and fitted.length>=chord.length else chord
                mode = "straight"
        if rebuild and mode == "straight" and source.wid_est > 0:
            proposed = simplified.buffer(source.wid_est/2,cap_style=2).intersection(polygon)
            if proposed.geom_type == "Polygon" and proposed.is_valid and proposed.area >= .85*polygon.area:
                output.at[index,"geometry"] = proposed
        clipped = _line_part(simplified.intersection(output.at[index,"geometry"]))
        if clipped is not None and clipped.length > 0:
            lines.append(dict(log_id=item.get("log_id",item.part_id),part_id=int(item.part_id),
                              split_src=int(item.split_src),track_id=int(item.get("track_id",0)),
                              line_mode=mode,length_m=clipped.length,geometry=clipped))
    return output,gpd.GeoDataFrame(lines,columns=["log_id","part_id","split_src","track_id","line_mode","length_m","geometry"],crs=parts.crs)
