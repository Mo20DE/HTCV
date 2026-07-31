import argparse
import json
import math
import re
import sys
from pathlib import Path

import bpy
from mathutils import Vector


# ============================================================
# DEFAULTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

JSON_PATH = PROJECT_ROOT / "sample_cat_dlc_keypoints.json"
OUTPUT_BLEND_PATH = PROJECT_ROOT / "outputs" / "Cat_Simple_Anim_DLC_Mapped.blend"

ARMATURE_NAME = "Arm_Cat"
KEYPOINT_COLLECTION = "DLC_Keypoints"
KEYPOINT_PARENT_NAME = "DLC_Keypoints_Transform"
LEG_TARGET_COLLECTION = "DLC_LegTargets"

FRAME_START = 1

SCALE = 0.01
X_OFFSET = 960.0
Y_OFFSET = 540.0
INVERT_IMAGE_Y = True
DEPTH_Y = 0.0

MIN_LIKELIHOOD = 0.7
POINT_RADIUS = 0.05

ROT_Z_DEGREES = -90.0
KEYPOINT_GROUP_SCALE = None
FIT_MARGIN = 0.95
ANCHOR_KEYPOINT = "kp_back_middle"

# From the known working mapped cat reference file.
ARMATURE_REFERENCE_Y = -2.0463171005249023
MODEL_ROT_Z_DEGREES = 180.0


# Official DeepLabCut SuperAnimal-Quadruped 39-keypoint output order. The
# JSON stores arrays without names, so these names must stay index-aligned.
BODY_PART_NAMES = [
    "nose",
    "upper_jaw",
    "lower_jaw",
    "mouth_end_right",
    "mouth_end_left",
    "right_eye",
    "right_earbase",
    "right_earend",
    "right_antler_base",
    "right_antler_end",
    "left_eye",
    "left_earbase",
    "left_earend",
    "left_antler_base",
    "left_antler_end",
    "neck_base",
    "neck_end",
    "throat_base",
    "throat_end",
    "back_base",
    "back_end",
    "back_middle",
    "tail_base",
    "tail_end",
    "front_left_thai",
    "front_left_knee",
    "front_left_paw",
    "front_right_thigh",
    "front_right_knee",
    "front_right_paw",
    "back_left_paw",
    "back_left_thigh",
    "back_right_thai",
    "back_left_knee",
    "back_right_knee",
    "back_right_paw",
    "belly_bottom",
    "body_middle_right",
    "body_middle_left",
]

HIDDEN_BODY_PART_NAMES = {
    # These detections are consistently displaced in the supplied cat clip.
    "right_antler_end",
    "left_antler_end",
    "tail_end",
}

FIT_BODY_PART_NAMES = [
    name for name in BODY_PART_NAMES
    if name not in HIDDEN_BODY_PART_NAMES
]


MAPPING_SPECS = [
    {
        "constraint": "DLC_Cat_front_left_paw",
        "bone": "Helper_foot_f.L",
        # Camera/model orientation is mirrored, so DLC right drives rig left.
        "keypoint": "kp_front_right_paw",
        "target": "DLC_Target_front_left_paw",
        "influence": 1.0,
        "motion_scale": 0.38,
        "max_motion_y": 0.11,
        "max_motion_z": 0.065,
        "smooth_window": 4,
        "use_x": True,
        "use_y": True,
        "use_z": True,
    },
    {
        "constraint": "DLC_Cat_front_right_paw",
        "bone": "Helper_foot_f.R",
        "keypoint": "kp_front_left_paw",
        "target": "DLC_Target_front_right_paw",
        "influence": 1.0,
        "motion_scale": 0.38,
        "max_motion_y": 0.11,
        "max_motion_z": 0.065,
        "smooth_window": 4,
        "use_x": True,
        "use_y": True,
        "use_z": True,
    },
    {
        "constraint": "DLC_Cat_back_left_paw",
        "bone": "Helper_claw_b.L",
        "keypoint": "kp_back_right_paw",
        "target": "DLC_Target_back_left_paw",
        "influence": 1.0,
        "motion_scale": 0.45,
        "max_motion_y": 0.14,
        "max_motion_z": 0.08,
        "smooth_window": 3,
        "use_x": True,
        "use_y": True,
        "use_z": True,
    },
    {
        "constraint": "DLC_Cat_back_right_paw",
        "bone": "Helper_claw_b.R",
        "keypoint": "kp_back_left_paw",
        "target": "DLC_Target_back_right_paw",
        "influence": 1.0,
        "motion_scale": 0.30,
        "max_motion_y": 0.09,
        "max_motion_z": 0.055,
        "smooth_window": 6,
        "use_x": True,
        "use_y": True,
        "use_z": True,
    },
]


def parse_args():
    parser = argparse.ArgumentParser(description="Import cat DLC JSON keypoints and map them to Arm_Cat.")
    parser.add_argument("--json", type=Path, default=JSON_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_BLEND_PATH)
    parser.add_argument("--save", action="store_true", help="Save the resulting .blend file.")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--min-likelihood", type=float, default=MIN_LIKELIHOOD)
    parser.add_argument("--no-arm-align", action="store_true")
    parser.add_argument("--keypoint-scale", type=float, default=KEYPOINT_GROUP_SCALE)
    parser.add_argument(
        "--mapping-mode",
        choices=("visual", "constraints"),
        default="constraints",
        help=(
            "visual imports animated keypoints and aligns the whole cat rig; "
            "constraints also adds scaled bone Copy Location constraints."
        ),
    )
    parser.add_argument("--rotation-z", type=float, default=ROT_Z_DEGREES)
    parser.add_argument("--model-rotation-z", type=float, default=MODEL_ROT_Z_DEGREES)
    parser.add_argument("--no-center-world", action="store_true")

    argv = sys.argv
    if "--" in argv:
        return parser.parse_args(argv[argv.index("--") + 1:])
    return parser.parse_args([])


def safe_name(name):
    name = str(name).strip()
    name = re.sub(r"[^0-9a-zA-Z_]+", "_", name)
    return name.strip("_")


def csv_to_blender_location(x_px, y_px):
    x = (x_px - X_OFFSET) * SCALE
    z = -(y_px - Y_OFFSET) * SCALE if INVERT_IMAGE_Y else (y_px - Y_OFFSET) * SCALE
    return (x, DEPTH_Y, z)


def remove_object(name):
    obj = bpy.data.objects.get(name)
    if obj is not None:
        bpy.data.objects.remove(obj, do_unlink=True)


def remove_collection(name):
    coll = bpy.data.collections.get(name)
    if coll is None:
        return

    for obj in list(coll.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    bpy.data.collections.remove(coll)


def get_or_create_collection(name):
    collection = bpy.data.collections.get(name)
    if collection is None:
        collection = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(collection)
    return collection


def create_material():
    material = bpy.data.materials.get("DLC_Keypoint_Material_Cat")
    if material is None:
        material = bpy.data.materials.new("DLC_Keypoint_Material_Cat")
    material.diffuse_color = (1.0, 0.15, 0.05, 1.0)
    return material


def create_keypoint_object(name, collection, material):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=16,
        ring_count=8,
        radius=POINT_RADIUS,
        location=(0, 0, 0),
    )

    obj = bpy.context.object
    obj.name = f"kp_{safe_name(name)}"
    obj.data.name = f"{obj.name}_mesh"

    if len(obj.data.materials) == 0:
        obj.data.materials.append(material)
    else:
        obj.data.materials[0] = material

    collection.objects.link(obj)
    for coll in list(obj.users_collection):
        if coll != collection:
            coll.objects.unlink(obj)

    return obj


def bounds_from_vectors(vectors):
    if not vectors:
        raise ValueError("Keine Punkte fuer Bounds vorhanden.")

    mins = [min(v[i] for v in vectors) for i in range(3)]
    maxs = [max(v[i] for v in vectors) for i in range(3)]
    center = tuple((mins[i] + maxs[i]) * 0.5 for i in range(3))
    dims = tuple(maxs[i] - mins[i] for i in range(3))
    return mins, maxs, center, dims


def visible_keypoint_objects():
    return [
        obj for obj in bpy.data.objects
        if obj.name.startswith("kp_") and not obj.hide_viewport
    ]


def get_cat_mesh_bounds():
    depsgraph = bpy.context.evaluated_depsgraph_get()
    vectors = []

    for obj in bpy.data.objects:
        if obj.type != "MESH" or not obj.name.startswith("Cat") or obj.hide_viewport:
            continue

        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            for vertex in mesh.vertices:
                vectors.append(evaluated.matrix_world @ vertex.co)
        finally:
            evaluated.to_mesh_clear()

    if not vectors:
        raise ValueError("Keine sichtbaren Cat-Mesh-Vertices gefunden.")

    return bounds_from_vectors(vectors)


def get_keypoint_local_bounds(objects_by_name, names):
    vectors = []
    for name in names:
        obj = objects_by_name.get(name)
        if obj is not None and not obj.hide_viewport:
            vectors.append(obj.location.copy())
    return bounds_from_vectors(vectors)


def get_keypoint_world_bounds(names):
    vectors = []
    for name in names:
        obj = bpy.data.objects.get(f"kp_{name}")
        if obj is not None and not obj.hide_viewport:
            vectors.append(obj.matrix_world.translation.copy())
    return bounds_from_vectors(vectors)


def compute_auto_keypoint_scale(objects_by_name):
    _, _, _, cat_dims = get_cat_mesh_bounds()
    _, _, _, keypoint_dims = get_keypoint_local_bounds(objects_by_name, FIT_BODY_PART_NAMES)

    if keypoint_dims[0] <= 0.0 or keypoint_dims[2] <= 0.0:
        raise ValueError("Keypoint-Bounds sind ungueltig, Auto-Scale nicht moeglich.")

    length_scale = cat_dims[1] / keypoint_dims[0]
    height_scale = cat_dims[2] / keypoint_dims[2]
    return min(length_scale, height_scale) * FIT_MARGIN


def set_visibility_keyframe(obj, frame, visible):
    obj.hide_viewport = not visible
    obj.hide_render = not visible
    obj.keyframe_insert(data_path="hide_viewport", frame=frame)
    obj.keyframe_insert(data_path="hide_render", frame=frame)


def load_keypoint_frames(json_path, max_frames):
    if not json_path.exists():
        raise FileNotFoundError(f"JSON-Datei nicht gefunden: {json_path}")

    with json_path.open("r", encoding="utf-8") as f:
        frames = json.load(f)

    if not isinstance(frames, list) or len(frames) == 0:
        raise ValueError("JSON muss eine nicht-leere Frame-Liste sein.")

    if max_frames is not None:
        frames = frames[:max_frames]

    for frame_index, frame_data in enumerate(frames):
        try:
            points = frame_data["bodyparts"][0]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(f"Frame {frame_index} hat nicht das erwartete bodyparts[0]-Format.") from exc

        if len(points) != len(BODY_PART_NAMES):
            raise ValueError(
                f"Frame {frame_index} hat {len(points)} Punkte, erwartet sind {len(BODY_PART_NAMES)}."
            )

    return frames


def import_keypoints(frames, min_likelihood):
    remove_object(KEYPOINT_PARENT_NAME)
    remove_collection(KEYPOINT_COLLECTION)

    collection = bpy.data.collections.new(KEYPOINT_COLLECTION)
    bpy.context.scene.collection.children.link(collection)
    material = create_material()

    objects_by_name = {}
    for name in BODY_PART_NAMES:
        if name in HIDDEN_BODY_PART_NAMES:
            continue
        objects_by_name[name] = create_keypoint_object(name, collection, material)

    for frame_offset, frame_data in enumerate(frames):
        blender_frame = FRAME_START + frame_offset
        points = frame_data["bodyparts"][0]

        for index, name in enumerate(BODY_PART_NAMES):
            if name in HIDDEN_BODY_PART_NAMES:
                continue

            obj = objects_by_name[name]
            point = points[index]

            if len(point) < 2:
                set_visibility_keyframe(obj, blender_frame, False)
                continue

            likelihood = float(point[2]) if len(point) > 2 and point[2] is not None else 1.0
            if likelihood < min_likelihood:
                set_visibility_keyframe(obj, blender_frame, False)
                continue

            obj.location = csv_to_blender_location(float(point[0]), float(point[1]))
            obj.keyframe_insert(data_path="location", frame=blender_frame)
            set_visibility_keyframe(obj, blender_frame, True)

    bpy.context.scene.frame_start = FRAME_START
    bpy.context.scene.frame_end = FRAME_START + len(frames) - 1
    bpy.context.scene.frame_set(FRAME_START)
    bpy.context.view_layer.update()

    return collection, objects_by_name


def transform_keypoint_group(collection, objects_by_name, requested_scale=None, rotation_z_degrees=ROT_Z_DEGREES):
    anchor = bpy.data.objects.get(ANCHOR_KEYPOINT)
    if anchor is None:
        raise ValueError(f"Anchor-Keypoint nicht gefunden: {ANCHOR_KEYPOINT}")

    bpy.context.scene.frame_set(FRAME_START)
    bpy.context.view_layer.update()

    anchor_world = anchor.matrix_world.translation.copy()

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=anchor_world)
    parent = bpy.context.object
    parent.name = KEYPOINT_PARENT_NAME

    for obj in collection.objects:
        world_matrix = obj.matrix_world.copy()
        obj.parent = parent
        obj.matrix_world = world_matrix

    keypoint_scale = requested_scale
    if keypoint_scale is None:
        keypoint_scale = compute_auto_keypoint_scale(objects_by_name)

    parent.rotation_euler = (0.0, 0.0, math.radians(rotation_z_degrees))
    parent.scale = (keypoint_scale, keypoint_scale, keypoint_scale)
    bpy.context.view_layer.update()

    return parent, keypoint_scale


def clear_old_cat_constraints(pbone):
    for constraint in list(pbone.constraints):
        if constraint.name.startswith("DLC_Cat_"):
            pbone.constraints.remove(constraint)


def clear_all_old_cat_constraints(armature):
    removed = 0
    for pbone in armature.pose.bones:
        before = len(pbone.constraints)
        clear_old_cat_constraints(pbone)
        removed += before - len(pbone.constraints)
    return removed


def get_bone_head_world(armature, bone_name):
    return armature.matrix_world @ armature.pose.bones[bone_name].head


def create_leg_target_object(name, collection, location):
    remove_object(name)

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=location)
    target = bpy.context.object
    target.name = name
    target.empty_display_size = 0.06

    collection.objects.link(target)
    for coll in list(target.users_collection):
        if coll != collection:
            coll.objects.unlink(target)

    return target


def clamp(value, min_value, max_value):
    return max(min_value, min(max_value, value))


def smoothed_vectors_by_frame(keypoint, window_radius=3):
    scene = bpy.context.scene
    frames = list(range(scene.frame_start, scene.frame_end + 1))
    raw_positions = []

    for frame in frames:
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        raw_positions.append(keypoint.matrix_world.translation.copy())

    smoothed = {}
    for index, frame in enumerate(frames):
        start = max(0, index - window_radius)
        end = min(len(raw_positions), index + window_radius + 1)
        total = Vector((0.0, 0.0, 0.0))

        for position in raw_positions[start:end]:
            total += position

        smoothed[frame] = total / (end - start)

    scene.frame_set(scene.frame_start)
    bpy.context.view_layer.update()

    return smoothed


def animate_leg_target_from_keypoint(target, keypoint, start_location, spec):
    scene = bpy.context.scene
    motion_scale = spec.get("motion_scale", 1.0)
    max_motion_y = spec.get("max_motion_y")
    max_motion_z = spec.get("max_motion_z")
    positions = smoothed_vectors_by_frame(
        keypoint,
        window_radius=spec.get("smooth_window", 3),
    )
    keypoint_start = positions[scene.frame_start].copy()

    for frame in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(frame)
        bpy.context.view_layer.update()

        delta = (positions[frame] - keypoint_start) * motion_scale
        delta.x = 0.0

        if max_motion_y is not None:
            delta.y = clamp(delta.y, -max_motion_y, max_motion_y)

        if max_motion_z is not None:
            delta.z = clamp(delta.z, -max_motion_z, max_motion_z)

        target.location = start_location + delta
        target.keyframe_insert(data_path="location", frame=frame)

    scene.frame_set(scene.frame_start)
    bpy.context.view_layer.update()


def create_leg_targets(armature):
    remove_collection(LEG_TARGET_COLLECTION)
    collection = get_or_create_collection(LEG_TARGET_COLLECTION)
    targets = {}

    for spec in MAPPING_SPECS:
        bone_name = spec["bone"]
        keypoint = bpy.data.objects.get(spec["keypoint"])

        if bone_name not in armature.pose.bones:
            print(f"Bone nicht gefunden, Target uebersprungen: {bone_name}")
            continue

        if keypoint is None:
            print(f"Keypoint nicht gefunden, Target uebersprungen: {spec['keypoint']}")
            continue

        start_location = get_bone_head_world(armature, bone_name)
        target = create_leg_target_object(spec["target"], collection, start_location)
        animate_leg_target_from_keypoint(
            target,
            keypoint,
            start_location,
            spec,
        )
        targets[spec["target"]] = target

    return targets


def add_copy_location_constraint(armature, spec, target):
    bone_name = spec["bone"]

    if bone_name not in armature.pose.bones:
        print(f"Bone nicht gefunden, uebersprungen: {bone_name}")
        return False

    if target is None:
        print(f"Target nicht gefunden, uebersprungen: {spec['target']}")
        return False

    pbone = armature.pose.bones[bone_name]
    clear_old_cat_constraints(pbone)

    constraint = pbone.constraints.new(type="COPY_LOCATION")
    constraint.name = spec["constraint"]
    constraint.target = target
    constraint.target_space = "WORLD"
    constraint.owner_space = "WORLD"
    constraint.influence = spec["influence"]
    constraint.use_x = spec["use_x"]
    constraint.use_y = spec["use_y"]
    constraint.use_z = spec["use_z"]

    return True


def align_armature(armature, parent, model_rotation_z_degrees=MODEL_ROT_Z_DEGREES):
    armature.location.x = parent.location.x
    armature.location.y = ARMATURE_REFERENCE_Y
    armature.location.z = 0.0
    armature.rotation_euler = (
        0.0,
        0.0,
        math.radians(model_rotation_z_degrees),
    )
    bpy.context.view_layer.update()


def clear_armature_object_location_animation(armature):
    if armature.animation_data and armature.animation_data.action:
        action = armature.animation_data.action
        if not hasattr(action, "fcurves"):
            return
        for fcurve in list(action.fcurves):
            if fcurve.data_path == "location":
                action.fcurves.remove(fcurve)


def offset_armature_location_keyframes(armature, delta):
    if not (armature.animation_data and armature.animation_data.action):
        return

    action = armature.animation_data.action
    if not hasattr(action, "fcurves"):
        return

    for fcurve in action.fcurves:
        if fcurve.data_path != "location" or fcurve.array_index > 2:
            continue

        axis_delta = delta[fcurve.array_index]
        for keyframe in fcurve.keyframe_points:
            keyframe.co_ui.y += axis_delta
            keyframe.handle_left.y += axis_delta
            keyframe.handle_right.y += axis_delta


def animate_armature_object_to_keypoints(armature):
    bpy.context.scene.frame_set(bpy.context.scene.frame_start)
    bpy.context.view_layer.update()


def center_scene_on_cat(armature, parent):
    scene = bpy.context.scene
    scene.frame_set(scene.frame_start)
    bpy.context.view_layer.update()

    _, _, cat_center, _ = get_cat_mesh_bounds()
    delta = (-cat_center[0], -cat_center[1], -cat_center[2])

    armature.location.x += delta[0]
    armature.location.y += delta[1]
    armature.location.z += delta[2]
    offset_armature_location_keyframes(armature, delta)

    parent.location.x += delta[0]
    parent.location.y += delta[1]
    parent.location.z += delta[2]

    bpy.context.view_layer.update()
    return delta


def prepare_cat_rig(parent, align_arm=True, model_rotation_z_degrees=MODEL_ROT_Z_DEGREES):
    armature = bpy.data.objects.get(ARMATURE_NAME)
    if armature is None:
        raise ValueError(f"Armature nicht gefunden: {ARMATURE_NAME}")
    if armature.type != "ARMATURE":
        raise ValueError(f"{ARMATURE_NAME} ist keine Armature.")

    removed = clear_all_old_cat_constraints(armature)

    if align_arm:
        align_armature(armature, parent, model_rotation_z_degrees=model_rotation_z_degrees)
        animate_armature_object_to_keypoints(armature)

    return armature, removed


def map_cat_rig(
    parent,
    align_arm=True,
    mapping_mode="visual",
    model_rotation_z_degrees=MODEL_ROT_Z_DEGREES,
):
    armature, removed = prepare_cat_rig(
        parent,
        align_arm=align_arm,
        model_rotation_z_degrees=model_rotation_z_degrees,
    )

    if mapping_mode == "visual":
        bpy.context.view_layer.update()
        return 0, removed

    targets = create_leg_targets(armature)
    mapped = 0
    for spec in MAPPING_SPECS:
        if add_copy_location_constraint(armature, spec, targets.get(spec["target"])):
            mapped += 1

    bpy.context.view_layer.update()
    return mapped, removed


def apply_leg_constraints(armature):
    targets = create_leg_targets(armature)
    mapped = 0

    for spec in MAPPING_SPECS:
        if add_copy_location_constraint(armature, spec, targets.get(spec["target"])):
            mapped += 1

    bpy.context.view_layer.update()
    return mapped


def main():
    args = parse_args()

    frames = load_keypoint_frames(args.json, args.max_frames)
    collection, objects_by_name = import_keypoints(frames, args.min_likelihood)
    parent, keypoint_scale = transform_keypoint_group(
        collection,
        objects_by_name,
        requested_scale=args.keypoint_scale,
        rotation_z_degrees=args.rotation_z,
    )
    armature, removed = prepare_cat_rig(
        parent,
        align_arm=not args.no_arm_align,
        model_rotation_z_degrees=args.model_rotation_z,
    )

    center_delta = (0.0, 0.0, 0.0)
    if not args.no_center_world:
        center_delta = center_scene_on_cat(armature, parent)

    mapped = 0
    if args.mapping_mode != "visual":
        mapped = apply_leg_constraints(armature)

    print("--------------------------------------------------")
    print("Cat DLC Pipeline fertig.")
    print("JSON:", args.json)
    print("Frames:", len(frames))
    print("Keypoints:", len(objects_by_name))
    print("Hidden outlier keypoints:", ", ".join(sorted(HIDDEN_BODY_PART_NAMES)))
    print("Keypoint scale:", keypoint_scale)
    print("Rotation Z:", args.rotation_z)
    print("Model rotation Z:", args.model_rotation_z)
    print("Center delta:", center_delta)
    print("Collection:", KEYPOINT_COLLECTION)
    print("Transform:", KEYPOINT_PARENT_NAME)
    print("Mapping mode:", args.mapping_mode)
    print("Removed old Cat constraints:", removed)
    print("Mapped constraints:", mapped, "/", len(MAPPING_SPECS))
    print("Timeline:", bpy.context.scene.frame_start, "-", bpy.context.scene.frame_end)

    if args.save:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.output))
        print("Gespeichert:", args.output)

    print("--------------------------------------------------")


if __name__ == "__main__":
    main()
