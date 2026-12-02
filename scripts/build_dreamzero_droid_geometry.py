"""Extract composed physical-body mesh geometry for custom DROID success scoring.

Requires USD core, NumPy and SciPy. Local geometry_sources contains the exact
public USD payloads plus the KLT visual dependency. This reads no policy outputs.
"""
from pxr import Usd,UsdGeom,Gf
from pathlib import Path
import argparse,hashlib,json,re
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--assets',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
a=args.assets;g=a/'geometry_sources';out={}
for scene,target,container in [(1,'rubiks_cube','_24_bowl'),(2,'_10_potted_meat_can','_25_mug'),(3,'_11_banana','small_KLT_visual_collision')]:
 text=(a/f'scene{scene}.usda').read_text();text=re.sub(r'@https://[^@]+/([^/@]+\.usd)@',lambda m:'@'+str(g/m.group(1))+'@',text);text=text.replace('@./table.usd@','@'+str(a/'table.usd')+'@');p=a/f'scene{scene}.local_geometry.usda';p.write_text(text)
 s=Usd.Stage.Open(str(p));cache=UsdGeom.XformCache();row={}
 for role,name in [('target',target),('container',container)]:
  prim=s.GetPrimAtPath('/World/'+name);m=cache.GetLocalToWorldTransform(prim);transform=Gf.Transform(m);q=transform.GetRotation().GetQuat();quat=np.r_[q.GetReal(),np.asarray(q.GetImaginary())];rot=Rotation.from_quat(quat[[1,2,3,0]]);pos=np.asarray(transform.GetTranslation());pts=[]
  for child in Usd.PrimRange(prim):
   if child.IsA(UsdGeom.Mesh):
    cm=cache.GetLocalToWorldTransform(child);pts.extend([list(cm.Transform(Gf.Vec3d(*v))) for v in UsdGeom.Mesh(child).GetPointsAttr().Get()])
  points=rot.inv().apply(np.asarray(pts)-pos);hull=points[ConvexHull(points).vertices];print(scene,role,name,len(points),len(hull),points.min(0),points.max(0),quat)
  row[role]={'name':name,'nominal_position':pos.tolist(),'nominal_quaternion_wxyz':quat.tolist(),'body_local_hull_points':hull.tolist(),'body_local_bounds':[points.min(0).tolist(),points.max(0).tolist()]}
 out[str(scene)]=row
out['source_geometry_files']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in g.glob('*.usd')}
p=args.output;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(out,indent=2)+'\n');print(p)
