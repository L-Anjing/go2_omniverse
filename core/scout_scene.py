"""Load inherited USD scenes and validate their composed external references."""
import os
from pathlib import Path
from pxr import Sdf, Usd, UsdGeom, UsdUtils
from isaacsim.core.utils.semantics import add_update_semantics
from core.semantic_labels import infer_semantic_class, canonical_semantic_class


def load_scene(stage, root, name):
    scene_root=Path(os.environ.get('THERMALNAV_SCENE_ROOT',str(Path(root)/'assets/env/big_scene')))
    scene=scene_root/name/(name+'_navigation.usda')
    if not scene.is_file():
        public={'office':'Office/office.usd','hospital':'Hospital/hospital.usd',
                'warehouse':'Simple_Warehouse/warehouse.usd'}
        explicit=os.environ.get('THERMALNAV_'+name.upper()+'_USD')
        scene=Path(explicit) if explicit else Path(os.environ.get('ISAAC_ASSETS_ROOT',''))/'Isaac/Environments'/public[name]
    if not scene.is_file():raise FileNotFoundError(str(scene)+'; set ISAAC_ASSETS_ROOT, THERMALNAV_SCENE_ROOT or THERMALNAV_'+name.upper()+'_USD to existing assets')
    layers,assets,unresolved=UsdUtils.ComputeAllDependencies(str(scene))
    if unresolved:
        # Repair only missing asset paths in memory; shared USD files are never saved.
        authored_root=os.environ.get('ISAAC_ASSETS_ROOT')
        office=(Path(root)/'assets/env/raw/Office').resolve()
        asset_root=Path(authored_root) if authored_root else office.parents[2]
        kit_root=Path(os.environ.get('CARB_APP_PATH',str(Path(os.environ.get('ISAAC_ROOT','/opt/isaac-sim-4.5'))/'kit')))
        for layer in layers:
            def remap(value,layer=layer):
                resolved=Sdf.ComputeAssetPathRelativeToLayer(layer,value)
                if Path(resolved).is_file():return value
                text=str(value).replace('\\','/')
                candidate=None
                if 'NVIDIA/' in text:
                    candidate=asset_root/'NVIDIA'/text.split('NVIDIA/',1)[1]
                elif '/Assets/Isaac/4.5/' in text:
                    candidate=asset_root/text.split('/Assets/Isaac/4.5/',1)[1]
                elif Path(text).name=='OmniPBR.mdl':
                    candidate=kit_root/'mdl/core/Base/OmniPBR.mdl'
                return str(candidate) if candidate is not None and candidate.is_file() else value
            UsdUtils.ModifyAssetPaths(layer,remap)
        layers,assets,unresolved=UsdUtils.ComputeAllDependencies(str(scene))
    if unresolved:raise RuntimeError('Scene external assets unresolved: '+str(unresolved[:20]))
    environment=stage.DefinePrim('/World/Environment','Xform')
    environment.GetReferences().AddReference(str(scene))
    # Preserve authored labels. Infer labels only where inherited assets omit them.
    for prim in Usd.PrimRange(environment):
        if prim.IsInstanceProxy() or not prim.IsA(UsdGeom.Gprim):continue
        labels=[a.Get() for a in prim.GetAttributes() if 'semanticData' in a.GetName()]
        authored=str(labels[0]).strip().lower() if labels else ''
        label=canonical_semantic_class(authored) if labels else infer_semantic_class(str(prim.GetPath()),name)
        lowered=str(prim.GetPath()).lower()
        if authored in ('ceiling','glass','equipment','heat_source','person'):label=authored
        elif 'ceiling' in lowered or 'overhead' in lowered:label='ceiling'
        elif 'glass' in lowered or 'window' in lowered:label='glass'
        elif authored.startswith('person'):label='person'
        if label in ('misc','other',''):label='unknown'
        add_update_semantics(prim,label)
    print('SCENE_ASSETS_READY '+name+' layers='+str(len(layers))+' assets='+str(len(assets)),flush=True)
    return environment


def free_floor_positions(stage,environment,origin=(0.,0.),radius=14.,clearance=.4,spacing=.7):
    """Scene-authoring candidates from actual floor and obstacle mesh bounds.

    This data stays inside the simulator; it is not a navigation map input.
    """
    import numpy as np
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'])
    floors=[];obstacles=[]
    for prim in Usd.PrimRange(environment,Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):continue
        bounds=cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if bounds.IsEmpty():continue
        lo,hi=bounds.GetMin(),bounds.GetMax()
        if hi[2]<-.15 or lo[2]>1.8:continue
        labels=[str(a.Get()).lower() for a in prim.GetAttributes() if 'semanticData' in a.GetName()]
        label=labels[0] if labels else infer_semantic_class(str(prim.GetPath()),'office')
        if label=='floor' and -.1<=hi[2]<=.2 and hi[0]-lo[0]>.5 and hi[1]-lo[1]>.5:
            floors.append((list(lo),list(hi)))
        elif hi[2]>.2 and lo[2]<1.8:
            obstacles.append([lo[0],hi[0],lo[1],hi[1]])
    obstacle=np.array(obstacles,dtype=float).reshape(-1,4)
    candidates={}
    for lo,hi in floors:
        xs=np.arange(max(lo[0]+clearance,origin[0]-radius),min(hi[0]-clearance,origin[0]+radius),spacing)
        ys=np.arange(max(lo[1]+clearance,origin[1]-radius),min(hi[1]-clearance,origin[1]+radius),spacing)
        for x in xs:
            for y in ys:
                if len(obstacle) and np.any((obstacle[:,0]-clearance<x)&(x<obstacle[:,1]+clearance)&(obstacle[:,2]-clearance<y)&(y<obstacle[:,3]+clearance)):continue
                candidates[(round(float(x),3),round(float(y),3))]=float(hi[2])
    points=[(x,y,z) for (x,y),z in candidates.items()]
    points.sort(key=lambda p:(p[0]-origin[0])**2+(p[1]-origin[1])**2)
    return points
