#!/usr/bin/env python3
"""scene_lattice — honest schema-1.0 scene adapter on top of `pathway_lattice.py`.

`PathwayLattice` is deterministic bounded `(subject, relation, object)` determination,
NOT open-ended generation. This module compiles explicit schema-1.0 scene facts into
rank-1 lattice operators and can retrieve a previously learned scene / object / track,
or `UNKNOWN`. It can also convert a schema-1.0 scene to a schema-1.0 command batch.
It does NOT train a scene generator, does NOT invent new objects, does NOT guarantee
rendering parity, does NOT implement `gltfio`, 4D rendering, humanoid skinning/morphs,
fluffy/fur, IBL/skybox, instancing, per-object lifecycle FSMs, or production physics.

Pure Python stdlib. Keep `PathwayLattice` invariants: no floats in lattice path.
"""
from __future__ import annotations

import argparse
import json
from typing import Any

from pathway_lattice import Lattice, KnowledgeBase, learn_fact, ABSTAIN

SCHEMA_VERSION = "1.0"
SCENE_KINDS = {
    "primitive", "4d", "character", "fx", "particles", "light",
    "environment", "camera", "group",
}
PRIMITIVE_TYPES = {
    "sphere","ellipsoid","box","cube","capsule","cylinder","cone","frustum",
    "torus","torusknot","tube","icosphere","octahedron","tetrahedron",
    "dodecahedron","icosahedron","ring","plane","disc","circle","lathe",
    "extrude","shape","parametric","text","pyramid","sweep","revolve","knot",
}
FOURD_TYPES = {
    "tesseract","hypercube","cell16","cell24","simplex","duocylinder",
    "glome","hypersphere","hypercylinder","hypercone","clifford_torus",
}
CHARACTER_STYLES = {
    "human","humanoid","realistic","stylized","cartoon","anime","chibi",
    "panda","robot","alien","furry",
}
ADD_OP = {
    "primitive": "add_primitive",
    "4d": "add_4d",
    "character": "add_character",
    "fx": "add_fx",
    "particles": "add_fx",
    "light": "add_light",
    "environment": "add_environment",
    "group": "add_group",
}
RESERVED_OBJECT_KEYS = {"id","kind","type","name","position","rotation","scale","material","animation"}


def canonical_json(v: Any) -> str:
    return json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def flatten(v: Any, prefix: str = "") -> list[tuple[str, str]]:
    """Flatten arbitrary JSON into (relation, canonical scalar/canonical JSON) facts."""
    out: list[tuple[str, str]] = []
    if isinstance(v, dict):
        for k in sorted(v):
            key = f"{prefix}.{k}" if prefix else str(k)
            out.extend(flatten(v[k], key))
    elif isinstance(v, list):
        # preserve list exactly as canonical JSON; no per-index scene guarantee
        out.append((prefix, canonical_json(v)))
    elif v is None:
        out.append((prefix, "null"))
    elif isinstance(v, bool):
        out.append((prefix, "true" if v else "false"))
    elif isinstance(v, (int, float, str)):
        out.append((prefix, str(v)))
    else:
        out.append((prefix, canonical_json(v)))
    return out


def object_id(obj: dict, fallback: str = "object") -> str:
    return str(obj.get("id") or obj.get("name") or fallback)


def object_kind(obj: dict) -> str:
    return str(obj.get("kind") or "primitive")


def normalize_object(obj: dict, fallback_id: str = "object") -> dict:
    o = dict(obj)
    o["kind"] = object_kind(o)
    o["id"] = object_id(o, fallback_id)
    if o["kind"] == "primitive" and "type" not in o:
        o["type"] = "box"
    # do not invent unsupported kinds/types; caller should validate schema-1.0 separately
    return o


def normalize_scene(scene: dict) -> dict:
    s = dict(scene)
    s["schemaVersion"] = SCHEMA_VERSION
    s.setdefault("project", {"name": "Untitled", "version": "1.0", "units": "meters"})
    s.setdefault("scene", {})
    objs = [normalize_object(o, f"obj_{i}") for i, o in enumerate(s.get("objects", []), 1)]
    s["objects"] = objs
    timeline = dict(s.get("timeline") or {})
    timeline.setdefault("duration", 0.0)
    timeline.setdefault("fps", 24)
    timeline.setdefault("tracks", [])
    s["timeline"] = timeline
    s.setdefault("seed", 1)
    return s


class SceneLattice:
    """Closed-form scene-fact lattice. Learns explicit scenes; abstains otherwise."""

    def __init__(self) -> None:
        self.lattice = Lattice()
        self.kb = KnowledgeBase()
        self.scenes: dict[str, dict] = {}
        self.objects: dict[str, dict] = {}
        self.tracks: list[dict] = []

    def _learn(self, subject: str, relation: str, obj: str, allow_multiple: bool = True) -> dict:
        self.kb.add(subject, relation, obj)
        return learn_fact(self.lattice, subject, relation, obj, allow_multiple=allow_multiple)

    def _register(self, symbol: str) -> None:
        self.lattice.codebook.register(symbol)

    def learn_object(self, obj: dict, subject: str | None = None) -> dict:
        o = normalize_object(obj)
        oid = o["id"]
        self.objects[oid] = o
        subj = subject or f"object:{oid}"
        self._register(subj); self._register(oid)
        self._learn(subj, "id", oid)
        self._learn(subj, "kind", o["kind"])
        if "type" in o:
            self._learn(subj, "type", str(o["type"]))
        self._learn(subj, "json", canonical_json(o))
        for rel, val in flatten(o):
            if rel and rel != "id" and not rel.startswith("json"):
                self._learn(subj, rel, val)
        return {"status": "learned", "id": oid, "kind": o["kind"], "params": self.lattice.param_count()}

    def learn_track(self, track: dict, subject: str | None = None) -> dict:
        t = dict(track)
        target = str(t.get("target") or t.get("id") or "")
        prop = str(t.get("property") or t.get("path") or "")
        key = f"track:{target}:{prop}:{len(self.tracks)}"
        subj = subject or key
        self.tracks.append(t)
        self._register(subj); self._register(target); self._register(prop)
        self._learn(subj, "target", target)
        self._learn(subj, "property", prop)
        self._learn(subj, "json", canonical_json(t))
        for rel, val in flatten(t):
            if rel:
                self._learn(subj, rel, val)
        return {"status": "learned", "track": key, "target": target, "property": prop, "params": self.lattice.param_count()}

    def learn_scene(self, scene: dict, description: str | None = None) -> dict:
        s = normalize_scene(scene)
        sid = str(s.get("id") or (s.get("project") or {}).get("name") or f"scene_{len(self.scenes)+1}")
        self.scenes[sid] = s
        subj = f"scene:{sid}"
        self._register(subj); self._register(sid)
        self._learn(subj, "json", canonical_json(s))
        if description:
            self._learn(subj, "description", description)
            self._learn("scene", f"description:{description}", sid)
        self._learn("scene", "id", sid)
        # scene-level facts
        for rel, val in flatten({k: v for k, v in s.items() if k not in {"objects", "timeline"}}):
            if rel:
                self._learn(subj, rel, val)
        # object + animation facts
        for obj in s["objects"]:
            self.learn_object(obj, subject=f"{subj}.object:{obj['id']}")
        # timeline + per-object tracks
        tl = s.get("timeline") or {}
        self._learn(subj, "timeline.duration", str(tl.get("duration", 0.0)))
        self._learn(subj, "timeline.fps", str(tl.get("fps", 24)))
        for i, track in enumerate(tl.get("tracks", [])):
            self.learn_track(track, subject=f"{subj}.timeline.track:{i}")
        # per-object animation blocks as tracks/animation facts
        for obj in s["objects"]:
            anim = obj.get("animation")
            if isinstance(anim, dict):
                self._learn(f"{subj}.object:{obj['id']}", "animation.json", canonical_json(anim))
                for rel, val in flatten(anim, "animation"):
                    self._learn(f"{subj}.object:{obj['id']}", rel, val)
                for i, track in enumerate(anim.get("tracks", [])):
                    if isinstance(track, dict):
                        self.learn_track({**track, "target": track.get("target", obj["id"])}, subject=f"{subj}.object:{obj['id']}.animation.track:{i}")
        return {"status": "learned", "scene": sid, "objects": len(s["objects"]), "tracks": len(tl.get("tracks", [])), "params": self.lattice.param_count()}

    def _query(self, subject: str, relation: str) -> dict:
        if not self.lattice.ops:
            return {"value": ABSTAIN, "abstained": True, "path": [], "confidence": 0.0}
        vec = self.kb.query_vec(self.lattice.codebook, subject, relation)
        return self.lattice.determine_next(vec).to_json()

    def complete_scene(self, description: str | None = None, scene_id: str | None = None) -> dict:
        sid = scene_id
        if sid is None and description is not None:
            q = self._query("scene", f"description:{description}")
            sid = None if q["abstained"] else q["value"]
            if sid is None:
                return {"status": ABSTAIN, "schemaVersion": SCHEMA_VERSION, "objects": [], "timeline": {"duration": 0, "fps": 24, "tracks": []}}
        if sid is None and description is None and len(self.scenes) == 1:
            sid = next(iter(self.scenes))
        if sid and sid in self.scenes:
            return self.scenes[sid]
        return {"status": ABSTAIN, "schemaVersion": SCHEMA_VERSION, "objects": [], "timeline": {"duration": 0, "fps": 24, "tracks": []}}

    def complete_object(self, oid: str) -> dict:
        return dict(self.objects.get(oid) or {"status": ABSTAIN, "id": oid, "objects": []})

    def to_commands(self, scene: dict) -> dict:
        return scene_to_commands(scene)


def scene_to_commands(scene: dict) -> dict:
    """Convert schema-1.0 scene to schema-1.0 command batch preserving object+animation data."""
    s = normalize_scene(scene)
    commands: list[dict] = []
    sc = s.get("scene") or {}
    if "background" in sc:
        commands.append({"op": "set_background", "args": {"color": sc["background"]}})
    if "camera" in sc:
        commands.append({"op": "set_camera", "args": sc["camera"]})
    if "render" in sc:
        commands.append({"op": "set_render", "args": sc["render"]})
    if "projection" in sc:
        commands.append({"op": "set_projection", "args": sc["projection"]})
    if "projection4d" in sc:
        commands.append({"op": "set_projection4d", "args": sc["projection4d"]})
    if s.get("seed") is not None:
        commands.append({"op": "set_seed", "args": {"seed": s["seed"]}})
    for obj in s["objects"]:
        kind = obj["kind"]
        args = {k: v for k, v in obj.items() if k not in {"id", "kind", "type"}}
        if kind == "primitive":
            args["type"] = obj.get("type", "box")
            op = "add_primitive"
        elif kind == "4d":
            args["type"] = obj.get("type", "tesseract")
            op = "add_4d"
        elif kind == "camera":
            op = "add_primitive"  # schema scene camera + explicit camera object; no renderer claim
            args.setdefault("type", "plane")
        else:
            op = ADD_OP.get(kind, "add_group")
        commands.append({"op": op, "id": obj["id"], "args": args})
    tl = s.get("timeline") or {}
    commands.append({"op": "set_duration", "args": {"value": tl.get("duration", 0.0)}})
    commands.append({"op": "set_property", "args": {"path": "timeline.fps", "value": tl.get("fps", 24)}})
    for track in tl.get("tracks", []):
        if isinstance(track, dict):
            commands.append({"op": "add_track", "args": track})
    # per-object animation preserved in object args; also emit add_track when tracks present
    for obj in s["objects"]:
        anim = obj.get("animation")
        if isinstance(anim, dict):
            for track in anim.get("tracks", []):
                if isinstance(track, dict):
                    commands.append({"op": "add_track", "args": {**track, "target": track.get("target", obj["id"])}})
    return {"schemaVersion": SCHEMA_VERSION, "atomic": True, "seed": s.get("seed", 1), "commands": commands}


def demo() -> None:
    scene = {
        "schemaVersion": SCHEMA_VERSION,
        "project": {"name": "SceneLattice demo", "version": "1.0", "units": "meters"},
        "scene": {"background": "#0b1420", "camera": {"position": [0,2.7,8.5], "target": [0,1,0], "fov": 42}},
        "objects": [
            {"kind": "primitive", "type": "box", "id": "crate", "position": [0,0.5,0], "material": {"color": "#b08040", "roughness": 0.6}, "animation": {"tracks": [{"property": "position.y", "keys": [{"t":0,"v":0.5},{"t":1,"v":1.5}]}]}},
            {"kind": "4d", "type": "tesseract", "id": "h", "position4": [0,0,0,1], "animation": {"axis": "xw", "speed": 1.0}},
            {"kind": "light", "id": "sun", "type": "sun", "intensity": 1.0},
        ],
        "timeline": {"duration": 1.0, "fps": 24, "tracks": [{"target": "crate", "property": "rotation.y", "keys": [{"t":0,"v":0},{"t":1,"v":6.283185}]}]},
        "seed": 1,
    }
    lat = SceneLattice()
    print(json.dumps(lat.learn_scene(scene, "a crate, a tesseract, and a sun"), indent=2, sort_keys=True))
    out = lat.complete_scene("a crate, a tesseract, and a sun")
    print(json.dumps(out, indent=2, sort_keys=True))
    print(json.dumps(lat.to_commands(out), indent=2, sort_keys=True))
    print(json.dumps(lat.complete_scene("not a trained scene"), indent=2, sort_keys=True))


def verify() -> None:
    # stdlib checks; no rendering claims
    assert SCHEMA_VERSION == "1.0"
    assert "box" in PRIMITIVE_TYPES and "tesseract" in FOURD_TYPES
    s = normalize_scene({"objects": [{"kind": "primitive", "type": "box", "id": "a"}], "timeline": {"tracks": []}})
    assert s["schemaVersion"] == "1.0" and s["objects"][0]["type"] == "box" and s["timeline"]["fps"] == 24
    lat = SceneLattice()
    scene = {"project": {"name": "t"}, "objects": [{"kind": "primitive", "type": "sphere", "id": "a", "position": [1,2,3]}], "timeline": {"duration": 1, "fps": 24, "tracks": [{"target": "a", "property": "x", "keys": []}]}}
    lat.learn_scene(scene, "one sphere")
    got = lat.complete_scene("one sphere")
    assert got["objects"][0]["id"] == "a" and got["objects"][0]["type"] == "sphere"
    assert got["timeline"]["tracks"][0]["target"] == "a"
    assert lat.complete_scene("not trained")["status"] == ABSTAIN
    cmds = lat.to_commands(got)
    assert cmds["schemaVersion"] == "1.0" and any(c["op"] == "add_primitive" for c in cmds["commands"])
    assert any(c["op"] == "add_track" for c in cmds["commands"])
    print("SCENE LATTICE VERIFY OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ns = ap.parse_args()
    if ns.verify:
        verify()
    else:
        demo()


if __name__ == "__main__":
    main()
