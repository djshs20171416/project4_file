#!/usr/bin/env python3
"""턴테이블 운반 구조와 파이프를 Isaac Sim용 USD 모델로 만든다.

만드는 파일 (이 스크립트와 같은 폴더):
  turntable_front.usda   앞 로봇용: 어댑터 판 + 턴테이블(회전 관절) + 높이 블록 + V자 거치대
  turntable_rear.usda    뒤 로봇용: 어댑터 판 + 턴테이블(회전 관절) + 슬라이드(직선 관절) + V자 거치대
  pipe.usda              자재(파이프)
  carry_demo.usda        조립 확인용 장면: 두 구조를 TurtleBot 4 위 판 높이에 고정하고 파이프를 올려 둔 것

실행:
  pip install usd-core        (Isaac Sim의 python.sh로 돌리면 설치할 필요 없음)
  python make_turntable_usd.py

단위는 미터, 킬로그램, 위쪽이 +Z, 앞쪽(자재 길이 방향)이 +X.
각 구조의 원점은 어댑터 판 바닥면(= TurtleBot 4 위 판 윗면)이고, 턴테이블 회전축이 원점을 지난다.

아래 치수는 3D 모델(turntable_cad 폴더의 STEP·STL)과 같다. 구멍, 모따기, 클립은 뺀 단순 형상이다. (가정)이라고 적힌 값은 실물로 확인하지 않았다.
값을 바꾸고 다시 실행하면 파일 4개가 새로 만들어진다.
"""
import math
import os

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

# ----------------------------------------------------------------------------
# 치수 [m]. 3D 모델(/turntable_cad, STEP·STL)과 같은 값이다.
# ----------------------------------------------------------------------------
ADAPTER_SIZE = (0.131, 0.246, 0.005)   # 어댑터 판(좌우 반쪽 131×123 두 장을 한 덩어리로 단순화)
ADAPTER_CENTER_X = -0.0227             # 나사 구멍 4개의 가운데. 판이 회전축보다 뒤로 치우쳐 있다
HUB_DIAMETER = 0.130                   # 턴테이블 허브(아래판)
HUB_THICKNESS = 0.006
BEARING_DIAMETER = 0.120               # 회전판 베어링 (가정: 구매품 실측 필요)
BEARING_HEIGHT = 0.0085
TOP_DISK_DIAMETER = 0.110              # 앞 로봇 턴테이블 윗판
TOP_DISK_THICKNESS = 0.006
BLOCK_SIZE = (0.070, 0.080, 0.023)     # 앞 로봇 높이 블록
SLIDE_BASE = (0.170, 0.070, 0.008)     # 뒤 로봇 슬라이드 판
RAIL_SIZE = (0.150, 0.012, 0.008)      # MGN12 레일 150mm
RAIL_BLOCK_HEIGHT = 0.013              # 레일 바닥에서 블록 윗면까지 (MGN12H 규격값)
CARRIAGE_SIZE = (0.090, 0.080, 0.008)  # 슬라이드 캐리지
SLIDE_STROKE = 0.050                   # 슬라이드 이동 ±50mm
CRADLE_SIZE = (0.080, 0.096, 0.050)    # 거치대: 길이(자재 방향), 폭, 높이
CRADLE_FLOOR = 0.010                   # 거치대 바닥 두께
CRADLE_FLAT = 0.004                    # V자 홈 바닥의 평평한 폭
CRADLE_LIP = 0.006                     # V자 벽 윗면의 폭
CLIP_BAY = 0.026                       # 가운데 클립 자리 폭 (여기는 V자 벽이 없다)
PIPE_DIAMETER = 0.032                  # 자재 지름 (가정)
PIPE_LENGTH = 1.200                    # 자재 길이 (가정)

# 조립 확인용 장면
PIVOT_SPACING = 0.800                  # 두 회전축 사이 간격 (가정)
MOUNT_HEIGHT = 0.351                   # TurtleBot 4 표준형 높이. 위 판 윗면으로 봄 (가정)

# ----------------------------------------------------------------------------
# 질량 [kg]. 출력 부품은 3D 모델의 추정값(벽 4줄, 채움 40%), 구매 부품은 가정.
# 출력해서 저울로 잰 값으로 바꿀 것.
# ----------------------------------------------------------------------------
MASS_ADAPTER = 0.17          # 어댑터 반쪽 40g×2 + 허브 39g + 베어링 아래쪽 50g
MASS_TURNTABLE_FRONT = 0.21  # 윗판 30g + 높이 블록 35g + 거치대 66g + 베어링 위쪽 50g + 클립·볼트 30g
MASS_TURNTABLE_REAR = 0.21   # 슬라이드 판 48g + 레일 약 100g + 베어링 위쪽 50g + 볼트
MASS_CARRIAGE = 0.18         # 레일 블록 약 55g + 캐리지 26g + 거치대 66g + 클립·볼트 30g
MASS_PIPE = 4.0              # 설계 상한 4kg. 지름 32mm PVC 파이프 1.2m라면 약 0.46kg

# ----------------------------------------------------------------------------
# 마찰과 관절 (모두 가정)
# ----------------------------------------------------------------------------
FRICTION_RUBBER = (0.6, 0.5)   # 거치대 고무 패드 (정지, 운동)
FRICTION_PIPE = (0.6, 0.5)     # 파이프 표면. PhysX는 기본으로 두 면의 평균을 쓴다
FRICTION_PLA = (0.3, 0.25)     # 나머지 출력물
TURNTABLE_LIMIT_DEG = 180.0    # 배선 때문에 ±180°로 제한. None이면 제한 없음
TURNTABLE_DAMPING = 0.01       # 베어링 저항 [N·m·s/rad]
SLIDE_SPRING = 100.0           # 가운데 복귀 스프링 [N/m]
SLIDE_DAMPING = 2.0            # 슬라이드 저항 [N·s/m]

HERE = os.path.dirname(os.path.abspath(__file__))

COLOR_PLA = (0.85, 0.45, 0.10)
COLOR_METAL = (0.60, 0.62, 0.65)
COLOR_RUBBER = (0.10, 0.10, 0.10)
COLOR_PIPE = (0.75, 0.75, 0.78)


# ----------------------------------------------------------------------------
# 쌓는 높이 (TurtleBot 4 위 판 윗면 = 0)
# ----------------------------------------------------------------------------
def stack_heights():
    z = {}
    z["adapter_top"] = ADAPTER_SIZE[2]
    z["hub_top"] = z["adapter_top"] + HUB_THICKNESS
    z["bearing_top"] = z["hub_top"] + BEARING_HEIGHT
    z["top_disk_top"] = z["bearing_top"] + TOP_DISK_THICKNESS      # 앞 로봇
    z["slide_base_top"] = z["bearing_top"] + SLIDE_BASE[2]         # 뒤 로봇
    z["rail_block_top"] = z["slide_base_top"] + RAIL_BLOCK_HEIGHT
    z["cradle_bottom"] = z["rail_block_top"] + CARRIAGE_SIZE[2]
    # 앞 로봇의 높이 블록이 두 거치대의 높이를 맞춘다
    assert abs(z["top_disk_top"] + BLOCK_SIZE[2] - z["cradle_bottom"]) < 1e-6, \
        "높이 블록 두께가 슬라이드 높이와 맞지 않는다"
    z["v_bottom"] = z["cradle_bottom"] + CRADLE_FLOOR
    z["cradle_top"] = z["cradle_bottom"] + CRADLE_SIZE[2]
    # V자 벽은 45°. 두 벽을 아래로 늘이면 만나는 점이 v_bottom보다 FLAT/2 아래다.
    apex = z["v_bottom"] - CRADLE_FLAT / 2
    z["pipe_center"] = apex + (PIPE_DIAMETER / 2) * math.sqrt(2.0)
    return z


# ----------------------------------------------------------------------------
# 도우미
# ----------------------------------------------------------------------------
def new_stage(path, default_prim):
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, default_prim)
    stage.SetDefaultPrim(root.GetPrim())
    return stage, root


def physics_material(stage, path, static_f, dynamic_f):
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(static_f)
    api.CreateDynamicFrictionAttr(dynamic_f)
    api.CreateRestitutionAttr(0.0)
    return mat


def bind_physics_material(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def rigid_body(stage, path, mass):
    xf = UsdGeom.Xform.Define(stage, path)
    UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
    UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(mass)
    return xf


def box(stage, path, size, center, color, collide=True, mat=None):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        if mat:
            bind_physics_material(cube.GetPrim(), mat)
    return cube


def cylinder(stage, path, radius, height, center, axis, color, collide=True,
             mat=None):
    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateRadiusAttr(radius)
    cyl.CreateHeightAttr(height)
    cyl.CreateAxisAttr(axis)
    h = height / 2
    ext = {"X": (h, radius, radius), "Y": (radius, h, radius),
           "Z": (radius, radius, h)}[axis]
    cyl.CreateExtentAttr([tuple(-e for e in ext), ext])
    cyl.AddTranslateOp().Set(Gf.Vec3d(*center))
    cyl.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collide:
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
        if mat:
            bind_physics_material(cyl.GetPrim(), mat)
    return cyl


def v_wall(stage, path, side, x0, x1, z, mat):
    """V자 홈의 한쪽 벽 한 토막. 볼록한 기둥이라 볼록 껍질 충돌이 실제 모양과 같다.

    side=+1이면 +Y쪽 벽, -1이면 -Y쪽 벽. x0~x1은 자재 방향 범위.
    """
    hy = CRADLE_SIZE[1] / 2
    zb, zt = z["v_bottom"], z["cradle_top"]
    y_in_bottom = CRADLE_FLAT / 2
    y_in_top = hy - CRADLE_LIP
    assert abs((y_in_top - y_in_bottom) - (zt - zb)) < 1e-6, "V자 벽이 45°가 아니다"
    sec = [(side * y_in_bottom, zb), (side * hy, zb), (side * hy, zt),
           (side * y_in_top, zt)]
    pts = [Gf.Vec3f(x0, y, zz) for y, zz in sec] + \
          [Gf.Vec3f(x1, y, zz) for y, zz in sec]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
    mesh.CreateFaceVertexIndicesAttr(
        [0, 1, 2, 3, 7, 6, 5, 4, 0, 4, 5, 1, 1, 5, 6, 2, 2, 6, 7, 3,
         3, 7, 4, 0])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    ys = [p[0] for p in sec]
    mesh.CreateExtentAttr([(x0, min(ys), zb), (x1, max(ys), zt)])
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*COLOR_RUBBER)])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(
        "convexHull")
    bind_physics_material(mesh.GetPrim(), mat)
    return mesh


def cradle(stage, body_path, z, rubber, pla):
    """거치대: 바닥 상자 + V자 벽 네 토막(가운데 클립 자리는 비운다)."""
    box(stage, body_path + "/cradle_floor",
        (CRADLE_SIZE[0], CRADLE_SIZE[1], CRADLE_FLOOR),
        (0, 0, z["cradle_bottom"] + CRADLE_FLOOR / 2), COLOR_PLA, mat=pla)
    hx = CRADLE_SIZE[0] / 2
    for end, x0, x1 in (("front", CLIP_BAY / 2, hx), ("back", -hx, -CLIP_BAY / 2)):
        v_wall(stage, "%s/cradle_v_%s_left" % (body_path, end), +1, x0, x1, z, rubber)
        v_wall(stage, "%s/cradle_v_%s_right" % (body_path, end), -1, x0, x1, z, rubber)


def turntable_joint(stage, root, adapter, turntable, z):
    j = UsdPhysics.RevoluteJoint.Define(stage, root + "/turntable_joint")
    j.CreateBody0Rel().SetTargets([Sdf.Path(adapter)])
    j.CreateBody1Rel().SetTargets([Sdf.Path(turntable)])
    j.CreateAxisAttr("Z")
    anchor = Gf.Vec3f(0, 0, z["hub_top"] + BEARING_HEIGHT / 2)
    j.CreateLocalPos0Attr(anchor)
    j.CreateLocalPos1Attr(anchor)
    j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
    j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    if TURNTABLE_LIMIT_DEG is not None:
        j.CreateLowerLimitAttr(-TURNTABLE_LIMIT_DEG)
        j.CreateUpperLimitAttr(TURNTABLE_LIMIT_DEG)
    # 모터가 아니라 베어링 저항이다. 강성 0, 감쇠만 둔다.
    # USD의 회전 구동은 도(degree) 기준이라 rad 기준 값을 바꿔 넣는다.
    d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
    d.CreateTypeAttr("force")
    d.CreateStiffnessAttr(0.0)
    d.CreateDampingAttr(TURNTABLE_DAMPING * math.pi / 180.0)
    d.CreateTargetVelocityAttr(0.0)
    return j


# ----------------------------------------------------------------------------
# 부품 파일
# ----------------------------------------------------------------------------
def build_adapter(stage, root, z, pla):
    adapter = root + "/adapter_plate"
    rigid_body(stage, adapter, MASS_ADAPTER)
    box(stage, adapter + "/plate", ADAPTER_SIZE,
        (ADAPTER_CENTER_X, 0, ADAPTER_SIZE[2] / 2), COLOR_PLA, mat=pla)
    cylinder(stage, adapter + "/hub", HUB_DIAMETER / 2, HUB_THICKNESS,
             (0, 0, z["adapter_top"] + HUB_THICKNESS / 2), "Z", COLOR_PLA,
             mat=pla)
    cylinder(stage, adapter + "/bearing", BEARING_DIAMETER / 2, BEARING_HEIGHT,
             (0, 0, z["hub_top"] + BEARING_HEIGHT / 2), "Z", COLOR_METAL,
             collide=False)
    return adapter


def make_front(path):
    z = stack_heights()
    root = "/TurntableFront"
    stage, _ = new_stage(path, root)
    rubber = physics_material(stage, root + "/materials/rubber", *FRICTION_RUBBER)
    pla = physics_material(stage, root + "/materials/pla", *FRICTION_PLA)
    adapter = build_adapter(stage, root, z, pla)
    turntable = root + "/turntable"
    rigid_body(stage, turntable, MASS_TURNTABLE_FRONT)
    cylinder(stage, turntable + "/top_disk", TOP_DISK_DIAMETER / 2,
             TOP_DISK_THICKNESS,
             (0, 0, z["bearing_top"] + TOP_DISK_THICKNESS / 2), "Z", COLOR_PLA,
             mat=pla)
    box(stage, turntable + "/height_block", BLOCK_SIZE,
        (0, 0, z["top_disk_top"] + BLOCK_SIZE[2] / 2), COLOR_PLA, mat=pla)
    cradle(stage, turntable, z, rubber, pla)
    turntable_joint(stage, root, adapter, turntable, z)
    stage.GetRootLayer().Save()


def make_rear(path):
    z = stack_heights()
    root = "/TurntableRear"
    stage, _ = new_stage(path, root)
    rubber = physics_material(stage, root + "/materials/rubber", *FRICTION_RUBBER)
    pla = physics_material(stage, root + "/materials/pla", *FRICTION_PLA)
    adapter = build_adapter(stage, root, z, pla)
    turntable = root + "/turntable"
    rigid_body(stage, turntable, MASS_TURNTABLE_REAR)
    box(stage, turntable + "/slide_base", SLIDE_BASE,
        (0, 0, z["bearing_top"] + SLIDE_BASE[2] / 2), COLOR_PLA, mat=pla)
    box(stage, turntable + "/rail", RAIL_SIZE,
        (0, 0, z["slide_base_top"] + RAIL_SIZE[2] / 2), COLOR_METAL,
        collide=False)
    turntable_joint(stage, root, adapter, turntable, z)

    carriage = root + "/carriage"
    rigid_body(stage, carriage, MASS_CARRIAGE)
    block_h = RAIL_BLOCK_HEIGHT - 0.003
    box(stage, carriage + "/rail_block", (0.0454, 0.027, block_h),
        (0, 0, z["rail_block_top"] - block_h / 2), COLOR_METAL, collide=False)
    box(stage, carriage + "/carriage_plate", CARRIAGE_SIZE,
        (0, 0, z["rail_block_top"] + CARRIAGE_SIZE[2] / 2), COLOR_PLA, mat=pla)
    cradle(stage, carriage, z, rubber, pla)

    j = UsdPhysics.PrismaticJoint.Define(stage, root + "/slide_joint")
    j.CreateBody0Rel().SetTargets([Sdf.Path(turntable)])
    j.CreateBody1Rel().SetTargets([Sdf.Path(carriage)])
    j.CreateAxisAttr("X")
    anchor = Gf.Vec3f(0, 0, z["slide_base_top"] + RAIL_BLOCK_HEIGHT / 2)
    j.CreateLocalPos0Attr(anchor)
    j.CreateLocalPos1Attr(anchor)
    j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
    j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    j.CreateLowerLimitAttr(-SLIDE_STROKE)
    j.CreateUpperLimitAttr(SLIDE_STROKE)
    # 가운데 복귀 스프링. 모터가 아니다.
    d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear")
    d.CreateTypeAttr("force")
    d.CreateStiffnessAttr(SLIDE_SPRING)
    d.CreateDampingAttr(SLIDE_DAMPING)
    d.CreateTargetPositionAttr(0.0)
    stage.GetRootLayer().Save()


def make_pipe(path):
    root = "/Pipe"
    stage, xf = new_stage(path, root)
    UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
    UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(MASS_PIPE)
    mat = physics_material(stage, root + "/materials/pipe_surface",
                           *FRICTION_PIPE)
    cylinder(stage, root + "/tube", PIPE_DIAMETER / 2, PIPE_LENGTH, (0, 0, 0),
             "X", COLOR_PIPE, mat=mat)
    stage.GetRootLayer().Save()


def make_demo(path):
    """두 구조를 공중에 고정하고 파이프를 올린 장면. Play를 누르면 파이프가 앉는다."""
    z = stack_heights()
    stage, _ = new_stage(path, "/World")
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)

    floor_mat = physics_material(stage, "/World/materials/floor", 0.8, 0.7)
    box(stage, "/World/Ground", (6, 6, 0.02), (0, 0, -0.01),
        (0.35, 0.35, 0.35), mat=floor_mat)

    half = PIVOT_SPACING / 2
    units = (("Front", "turntable_front.usda", +half),
             ("Rear", "turntable_rear.usda", -half))
    for name, asset, x in units:
        prim = stage.DefinePrim("/World/" + name, "Xform")
        prim.GetReferences().AddReference("./" + asset)
        UsdGeom.Xformable(prim).AddTranslateOp().Set(
            Gf.Vec3d(x, 0, MOUNT_HEIGHT))
        # 로봇 대신 세계에 고정한다. 로봇에 올릴 때는 이 관절을 지우고
        # body0을 로봇의 위 판(또는 base_link)으로 한 고정 관절을 만든다.
        fix = UsdPhysics.FixedJoint.Define(
            stage, "/World/" + name + "_mount_fixed_joint")
        fix.CreateBody1Rel().SetTargets(
            [Sdf.Path("/World/" + name + "/adapter_plate")])
        fix.CreateLocalPos0Attr(Gf.Vec3f(x, 0, MOUNT_HEIGHT))
        fix.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        fix.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
        fix.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        # 로봇 자리 표시 (충돌 없음, 보기 전용)
        cylinder(stage, "/World/" + name + "_robot_placeholder", 0.17,
                 MOUNT_HEIGHT - 0.002, (x, 0, (MOUNT_HEIGHT - 0.002) / 2), "Z",
                 (0.25, 0.25, 0.28), collide=False)

    pipe = stage.DefinePrim("/World/Pipe", "Xform")
    pipe.GetReferences().AddReference("./pipe.usda")
    # 2mm 위에서 놓는다
    UsdGeom.Xformable(pipe).AddTranslateOp().Set(
        Gf.Vec3d(0, 0, MOUNT_HEIGHT + z["pipe_center"] + 0.002))
    stage.GetRootLayer().Save()


def main():
    z = stack_heights()
    make_front(os.path.join(HERE, "turntable_front.usda"))
    make_rear(os.path.join(HERE, "turntable_rear.usda"))
    make_pipe(os.path.join(HERE, "pipe.usda"))
    make_demo(os.path.join(HERE, "carry_demo.usda"))
    print("만든 파일: turntable_front.usda, turntable_rear.usda, pipe.usda, "
          "carry_demo.usda")
    print("쌓는 높이 [mm], 위 판 윗면 기준:")
    for key in ("adapter_top", "hub_top", "bearing_top", "cradle_bottom",
                "v_bottom", "pipe_center", "cradle_top"):
        print("  %-14s %6.1f" % (key, z[key] * 1000))
    print("  파이프 윗면    %6.1f" % ((z["pipe_center"] + PIPE_DIAMETER / 2) * 1000))

if __name__ == "__main__":
    main()
