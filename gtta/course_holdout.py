"""Deterministic 48-task compositional BFCL holdout and reference-call diagnostics.

Generates 48 unseen multi-turn tasks across `GorillaFileSystem` (3 templates x
8 instances) and `VehicleControlAPI` (3 templates x 8 instances) under a fixed
seed, verifies zero overlap (ID, prompt, initial state, and multi-turn call
signature) against all 200 BFCL `multi_turn_base` tasks, replays every
reference trajectory through the real BFCL simulator, and provides AST-normalized
call precision/recall diagnostics.
"""

import ast
from collections import Counter
import random

from .environment_switch import rate
from .io import digest
from .upstream import Environment, api_error, grade

FILES = "GorillaFileSystem"
VEHICLE = "VehicleControlAPI"


def filesystem(index, variant):
    """Build one of three multi-turn `GorillaFileSystem` compositional task templates."""
    name = f"map-{index}.txt"
    copy = f"snapshot-{index}.txt"
    payload = f"zone {index}\ninspection complete"
    if variant == 0:
        return (
            [f"Copy {name} to {copy}, then overwrite {name} with exactly {payload!r}.",
             f"Compare {copy} first and {name} second with the file difference tool."],
            [[f"cp(source={name!r}, destination={copy!r})",
              f"echo(content={payload!r}, file_name={name!r})"],
             [f"diff(file_name1={copy!r}, file_name2={name!r})"]],
        )
    if variant == 1:
        folder = f"archive-{index}"
        return (
            [f"Create {folder}, move {name} into it, then enter {folder}.",
             f"Overwrite {name} with exactly {payload!r}, then report its character count."],
            [[f"mkdir(dir_name={folder!r})", f"mv(source={name!r}, destination={folder!r})",
              f"cd(folder={folder!r})"],
             [f"echo(content={payload!r}, file_name={name!r})", f"wc(file_name={name!r}, mode='c')"]],
        )
    return (
        [f"Create {copy} with exactly {payload!r}, then display its contents.",
         f"Remove {copy}, then print the current directory."],
        [[f"echo(content={payload!r}, file_name={copy!r})", f"cat(file_name={copy!r})"],
         [f"rm(file_name={copy!r})", "pwd()"]],
    )


def vehicle(index, variant):
    """Build one of three multi-turn `VehicleControlAPI` compositional task templates."""
    doors = ("driver", "passenger", "rear_left", "rear_right")
    first, second = doors[index % 4], doors[(index + 1) % 4]
    amount = index % 7 + 2
    fan = 40 + index % 29
    temperature = 63 + index % 10
    if variant == 0:
        return (
            [f"Unlock only the {first} door and turn on the headlights.",
             f"Relock {first}, unlock only {second}, then show the door status.",
             "Turn off the headlights, then show the headlight status."],
            [[f"lockDoors(unlock=True, door={[first]!r})", "setHeadlights(mode='on')"],
             [f"lockDoors(unlock=False, door={[first]!r})", f"lockDoors(unlock=True, door={[second]!r})",
              "displayCarStatus(option='doors')"],
             ["setHeadlights(mode='off')", "displayCarStatus(option='headlights')"]],
        )
    if variant == 1:
        return (
            [f"Add {amount} gallons and switch on the headlights, then show fuel status.",
             "Turn off the headlights and engage the parking brake, then show parking brake status."],
            [[f"fillFuelTank(fuelAmount={amount})", "setHeadlights(mode='on')",
              "displayCarStatus(option='fuel')"],
             ["setHeadlights(mode='off')", "activateParkingBrake(mode='engage')",
              "displayCarStatus(option='parkingBrake')"]],
        )
    return (
        [f"Engage the parking brake and set climate to {temperature} Fahrenheit, fan {fan}, mode cool.",
         f"Release the parking brake, unlock only {first}, and show the climate status."],
        [["activateParkingBrake(mode='engage')",
          f"adjustClimateControl(temperature={temperature}, unit='fahrenheit', fanSpeed={fan}, mode='cool')"],
         ["activateParkingBrake(mode='release')", f"lockDoors(unlock=True, door={[first]!r})",
          "displayCarStatus(option='climate')"]],
    )


def generate(seed):
    """Deterministically construct 48 shuffled holdout tasks (2 domains x 3 templates x 8 cases)."""
    rng = random.Random(seed)
    cases = []
    for domain, builder in ((FILES, filesystem), (VEHICLE, vehicle)):
        for variant in range(3):
            for index in rng.sample(range(100, 999), 8):
                task_id = f"multi_turn_base_course_{domain}_{variant}_{index}"
                questions, reference = builder(index, variant)
                if domain == FILES:
                    state = {"root": {f"survey-{index}": {"type": "directory", "contents": {
                        f"map-{index}.txt": {
                            "type": "file", "content": f"survey {index}\ninspection outstanding"}}}}}
                else:
                    state = {"fuelLevel": float(10 + index % 12), "headLightStatus": "off",
                             "parkingBrakeStatus": "released", "acTemperature": float(18 + index % 8),
                             "doorStatus": dict.fromkeys(
                                 ("driver", "passenger", "rear_left", "rear_right"), "locked")}
                entry = {"id": task_id, "question": [[{"role": "user", "content": q}] for q in questions],
                         "initial_config": {domain: state}, "involved_classes": [domain],
                         "path": [f"{domain}.{call.split('(', 1)[0]}" for turn in reference for call in turn]}
                cases.append((entry, {"id": task_id, "ground_truth": reference, "template": variant}))
    rng.shuffle(cases)
    return {"seed": seed, "entries": [entry for entry, _ in cases],
            "labels": [label for _, label in cases]}


def signature(turns):
    """Extract per-turn bare function-name sequence to detect structural template overlap."""
    return tuple(tuple(call.split("(", 1)[0].rsplit(".", 1)[-1] for call in turn) for turn in turns)


def validate(bank, dev_entries, dev_labels):
    """Verify holdout non-overlap with `multi_turn_base` and pass live BFCL reference grading.

    Checks uniqueness across ID, prompt digest, initial-state digest, and
    multi-turn call signature, then executes every reference call in a live
    `Environment` and asserts `grade(...)["valid"]` is True.
    """
    dev_ids = {entry["id"] for entry in dev_entries}
    dev_goals = {digest(entry["question"]) for entry in dev_entries}
    dev_states = {digest(entry["initial_config"]) for entry in dev_entries}
    dev_signatures = {signature(label["ground_truth"]) for label in dev_labels}
    ids = set()
    templates = Counter()
    for entry, label in zip(bank["entries"], bank["labels"], strict=True):
        task_id = entry["id"]
        if (task_id != label["id"] or task_id in ids | dev_ids
                or digest(entry["question"]) in dev_goals or digest(entry["initial_config"]) in dev_states
                or signature(label["ground_truth"]) in dev_signatures):
            raise ValueError(f"Holdout overlaps development data: {task_id}")
        ids.add(task_id)
        templates[entry["involved_classes"][0], label["template"]] += 1
        reference = label["ground_truth"]
        decoded = [[[call] for call in turn] for turn in reference]
        with Environment(entry) as env:
            for turn in reference:
                for call in turn:
                    responses, _ = env.execute([call])
                    if len(responses) != 1 or any(api_error(response) for response in responses):
                        raise ValueError(f"Invalid reference action for {task_id}: {call}: {responses}")
        if not grade(entry, decoded, reference)["valid"]:
            raise ValueError(f"Reference replay failed for {task_id}")
    if templates != {(domain, variant): 8 for domain in (FILES, VEHICLE) for variant in range(3)}:
        raise ValueError("Expected eight cases per holdout template")
    return {"cases": len(ids), "templates": {f"{domain}/{variant}": count
                                             for (domain, variant), count in sorted(templates.items())}}


def normalize(call):
    """Canonicalize a call string to `(func_name, positional_ast, sorted_kwarg_ast)`."""
    expression = ast.parse(call, mode="eval").body
    return (ast.unparse(expression.func), tuple(ast.dump(arg) for arg in expression.args),
            tuple(sorted((kw.arg or "", ast.dump(kw.value)) for kw in expression.keywords)))


def reference_counts(trajectory, reference):
    """Count turn-aligned multiset matches against reference calls plus visible tool errors."""
    actual = [[normalize(call) for step in turn for call in step] for turn in trajectory["decoded"]]
    expected = [[normalize(call) for call in turn] for turn in reference]
    matches = sum(sum((Counter(a) & Counter(b)).values()) for a, b in zip(actual, expected, strict=True))
    return {"matched": matches, "executed": sum(map(len, actual)), "reference": sum(map(len, expected)),
            "errors": trajectory["tool_errors"]}


def call_rates(rows):
    """Aggregate reference precision, reference recall, and visible tool-error rate."""
    total = Counter()
    for row in rows:
        total.update(row["calls"])
    return {"reference_precision": rate(total["matched"], total["executed"]),
            "reference_recall": rate(total["matched"], total["reference"]),
            "visible_error": rate(total["errors"], total["executed"])}
