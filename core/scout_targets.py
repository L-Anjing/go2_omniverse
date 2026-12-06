"""Optional static character assets for sensor simulation; no truth publisher."""
from pathlib import Path
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from isaacsim.core.utils.semantics import add_update_semantics


def add_person(stage, path, xy, asset, height=1.7, label='person', floor_z=0.):
    asset=Path(asset).resolve()
    if not asset.is_file():raise FileNotFoundError(asset)
    parent=UsdGeom.Xform.Define(stage,path)
    visual=UsdGeom.Xform.Define(stage,path+'/visual')
    visual.GetPrim().GetReferences().AddReference(str(asset))
    source=Usd.Stage.Open(str(asset))
    if UsdGeom.GetStageUpAxis(source)==UsdGeom.Tokens.y:
        UsdGeom.XformCommonAPI(visual).SetRotate(Gf.Vec3f(90,0,0))
    bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(visual.GetPrim()).ComputeAlignedRange()
    low,high=bounds.GetMin(),bounds.GetMax();measured=high[2]-low[2]
    if measured<=0:raise ValueError('Invalid character asset bounds')
    UsdGeom.XformCommonAPI(parent).SetScale(Gf.Vec3f(height/measured))
    bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(visual.GetPrim()).ComputeAlignedRange()
    low,high=bounds.GetMin(),bounds.GetMax()
    UsdGeom.XformCommonAPI(parent).SetTranslate(Gf.Vec3d(xy[0]-(low[0]+high[0])/2,xy[1]-(low[1]+high[1])/2,.002+floor_z-low[2]))
    for prim in Usd.PrimRange(parent.GetPrim()):
        for attr in prim.GetAttributes():
            if 'semanticData' in attr.GetName():attr.Set(label)
        if prim.IsA(UsdGeom.Gprim):add_update_semantics(prim,label)
    collider=UsdGeom.Capsule.Define(stage,path+'_collision')
    collider.CreateRadiusAttr(.24);collider.CreateHeightAttr(1.2);collider.CreateAxisAttr('Z')
    UsdGeom.XformCommonAPI(collider).SetTranslate(Gf.Vec3d(xy[0],xy[1],floor_z+.85))
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim());collider.MakeInvisible()
    return parent.GetPrim()
