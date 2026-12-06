"""Optional, deterministic person-reference layer; no navigation dependencies.

Original Hospital and character USDs remain untouched. Ground truth is written
only to an evaluation file, never sent to exploration or detection nodes.
"""
import json
import os
from pathlib import Path


def inject_people(stage):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Semantics

    config = Path(os.environ.get("HOSPITAL_PEOPLE_CONFIG", "") or
                  Path(__file__).resolve().parents[1] / "configs/hospital_people.json")
    cfg = json.loads(config.read_text())
    assets = Path(os.environ["ISAAC_ASSETS_ROOT"]) / "Isaac/People/Characters"
    root = "/World/ThermalNavPeople"
    if stage.GetPrimAtPath(root):
        raise RuntimeError("People layer already exists; refusing duplicate injection")
    UsdGeom.Xform.Define(stage, root)
    # Conservative placement checks on the actual composed Hospital geometry.
    # This is scene construction/evaluation data, never a navigation map.
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    floors, obstacles = [], []
    for prim in stage.Traverse():
        if not str(prim.GetPath()).startswith("/World/hospital/") or not prim.IsA(UsdGeom.Gprim):
            continue
        b = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        low, high = b.GetMin(), b.GetMax()
        if high[2] < .12 and -.06 <= low[2] <= .06:
            floors.append((str(prim.GetPath()), low, high))
        elif high[2] >= .12 and low[2] <= cfg["height_m"]:
            obstacles.append((str(prim.GetPath()), low, high))
    records = []
    for person in cfg["people"]:
        x, y = person["xy"]
        supports = [p for p, lo, hi in floors if lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]]
        conflicts = [p for p, lo, hi in obstacles
                     if lo[0]-.25 < x < hi[0]+.25 and lo[1]-.25 < y < hi[1]+.25]
        if not supports or conflicts or x*x+y*y < 1.5*1.5:
            raise RuntimeError(f"Unsafe person placement {person['id']}: floor={supports}, conflicts={conflicts}")
        asset = assets / person["asset"] / (person["asset"] + ".usd")
        if not asset.is_file():
            raise FileNotFoundError(asset)
        path = root + "/" + person["id"]
        parent = UsdGeom.Xform.Define(stage, path)
        visual = UsdGeom.Xform.Define(stage, path + "/visual")
        visual.GetPrim().GetReferences().AddReference(str(asset))
        source = Usd.Stage.Open(str(asset))
        if UsdGeom.GetStageUpAxis(source) == UsdGeom.Tokens.y:
            UsdGeom.XformCommonAPI(visual).SetRotate(Gf.Vec3f(90, 0, 0))
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        bounds = cache.ComputeWorldBound(visual.GetPrim()).ComputeAlignedRange()
        lo, hi = bounds.GetMin(), bounds.GetMax()
        height = hi[2] - lo[2]
        if not 0.01 < height < 1000:
            raise RuntimeError(f"Invalid person bounds: {asset}: {bounds}")
        scale = cfg["height_m"] / height
        # Normalize referenced asset offsets/units without altering its source.
        api = UsdGeom.XformCommonAPI(parent)
        api.SetScale(Gf.Vec3f(scale))
        api.SetRotate(Gf.Vec3f(0, 0, person.get("yaw_deg", 0)))
        oriented = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(visual.GetPrim()).ComputeAlignedRange()
        low, high = oriented.GetMin(), oriented.GetMax()
        api.SetTranslate(Gf.Vec3d(person["xy"][0] - (low[0]+high[0])/2,
                                 person["xy"][1] - (low[1]+high[1])/2,
                                 0.002 - low[2]))
        # Bind-pose meshes are static. A separately authored static capsule is
        # the collision envelope; it does not render through other geometry.
        collider = UsdGeom.Capsule.Define(stage, root + "/" + person["id"] + "_collision")
        collider.CreateRadiusAttr(.24)
        collider.CreateHeightAttr(1.20)
        collider.CreateAxisAttr("Z")
        UsdGeom.XformCommonAPI(collider).SetTranslate(Gf.Vec3d(*person["xy"], .85))
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
        collider.MakeInvisible()
        for prim in Usd.PrimRange(parent.GetPrim()):
            # Referenced character roots contain legacy "person id:..."
            # class values. Override all inherited class annotations locally.
            for attr in prim.GetAttributes():
                if "semanticData" in attr.GetName():
                    attr.Set("person")
                elif "semanticType" in attr.GetName():
                    attr.Set("class")
            if prim.IsA(UsdGeom.Gprim):
                sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
                sem.CreateSemanticTypeAttr("class")
                sem.CreateSemanticDataAttr("person")
                prim.CreateAttribute("thermalnav:instance_id", Sdf.ValueTypeNames.String).Set(person["id"])
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        b = cache.ComputeWorldBound(parent.GetPrim()).ComputeAlignedRange()
        records.append(dict(instance_id=person["id"], kind="person_asset",
                            asset=str(asset), prim_path=path,
                            xy=person["xy"], location=person.get("location"),
                            placement_check="composed_usd_aabb_and_floor_support", floor_support_prims=supports,
                            visibility="evaluate_from_rendered_sensor_only", bounds_min=list(b.GetMin()),
                            bounds_max=list(b.GetMax())))
    occluders = []
    for item in cfg.get("occluders", []):
        # A reversible equipment-screen proxy tests partial occlusion of the
        # open-area person. Its y >= .5 m envelope leaves the main x corridor.
        cube = UsdGeom.Cube.Define(stage, root + "/" + item["id"])
        cube.CreateSizeAttr(1.)
        api = UsdGeom.XformCommonAPI(cube)
        api.SetScale(Gf.Vec3f(*item["size"]))
        api.SetTranslate(Gf.Vec3d(*item["center"]))
        cube.CreateDisplayColorAttr([Gf.Vec3f(.15, .3, .45)])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        sem = Semantics.SemanticsAPI.Apply(cube.GetPrim(), "Semantics")
        sem.CreateSemanticTypeAttr("class")
        sem.CreateSemanticDataAttr("equipment")
        occluders.append(dict(item, kind="synthetic_equipment_occluder"))
    output = Path(os.environ.get("HOSPITAL_PEOPLE_GT", "/tmp/thermalnav_hospital_people_gt.json"))
    output.write_text(json.dumps(dict(seed=cfg["seed"], frame="odom",
                                     purpose="offline_evaluation_only", people=records,
                                     occluders=occluders), indent=2))
    print(f"[Hospital people] injected {len(records)} referenced assets; evaluation GT: {output}", flush=True)
