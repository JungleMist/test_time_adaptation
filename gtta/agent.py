import copy
import time
from dataclasses import asdict

from .client import GenerationLimitError
from .decoding import settings
from .decoding.flexible import decode as flexible_decode

from .io import digest
from .decoding.official import decode_calls
from .upstream import (DYNAMICS_PROMPT_VERSION, Environment, api_error, docs_for,
                       system_prompt, task_dynamics)


RECOVERY_HINT = ("The last three tool steps repeated the same calls and returned the same results. "
                 "Use the results already available. If the current request is complete, answer it. "
                 "Otherwise choose a next action that advances the request.")


def repeated_step(steps):
    if len(steps) < 3:
        return False
    last = steps[-1]
    return bool(last.get("calls") and last.get("responses") and
                all(s.get("calls") == last["calls"] and s.get("responses") == last["responses"]
                    for s in steps[-3:-1]))


def run_episode(entry, client, max_steps, dynamics=None, exploration=False, tag_prefix="", decoding=None,
                improve_exploration=False, repeat_recovery=False, policy_max_tokens=None):
    """Policy sees only docs, current/past user messages, rules and tool responses.

    Diagnostic state is logged separately and never enters the model messages.
    """
    options = settings(decoding)
    flexible = options["mode"] == "flexible"
    request_options = {"allow_empty": True}
    if flexible and policy_max_tokens is not None:
        request_options["max_tokens"] = policy_max_tokens
    classes = entry["involved_classes"]
    documents = docs_for(classes) if flexible else None
    applied_dynamics = task_dynamics(entry["initial_config"], dynamics) if not exploration else None
    messages = [{"role": "system", "content": system_prompt(
        classes, applied_dynamics, exploration, environments=entry["initial_config"])}]
    if exploration and improve_exploration:
        messages[0]["content"] += (
            "\nThis is a simulator experiment. Choose concrete test values for ordinary free-form "
            "parameters. Obtain object IDs from public tool feedback or the given scenario. "
            "Use only authentication inputs supplied by the scenario or a public simulator setup. "
            "If blocked, try a documented prerequisite query when possible. "
            "Emit one call block like [function_name(arg=value)], without func_name= wrappers."
        )
    exploration_reminded = False
    log = {"id": entry["id"], "classes": classes, "exploration": exploration,
           "rules_sha256": digest(applied_dynamics), "rules": applied_dynamics,
           "source_rules_sha256": digest(dynamics), "dynamics_prompt_version": DYNAMICS_PROMPT_VERSION,
           "decoded": [], "turns": [],
           "tool_calls": 0, "tool_errors": 0, "decode_errors": 0, "step_limit_hits": 0}
    log["decoding"] = options
    log["repair_requests"] = 0
    started = time.monotonic()
    with Environment(entry) as env:
        log["initial_state_diagnostic"] = env.state()
        for turn_idx, turn in enumerate(entry["question"]):
            messages.extend(copy.deepcopy(turn))
            turn_log = {"query": turn, "steps": [], "stop_reason": None}
            decoded_turn = []
            reminded = False
            for step in range(max_steps):
                tag = f"{tag_prefix}{entry['id']}/turn{turn_idx}/step{step}"
                item = {"step": step, "assistant": ""}
                turn_log["steps"].append(item)
                repairs = options["repair_attempts"] if flexible else 0
                for attempt in range(repairs + 1):
                    request_tag = f"{tag}/repair{attempt}" if attempt else tag
                    try:
                        raw = client.complete(messages, "policy", request_tag, **request_options)
                    except GenerationLimitError:
                        if "max_tokens" not in request_options:
                            raise
                        item["generation_limit_request"] = request_tag
                        turn_log["stop_reason"] = "generation_limit"
                        break
                    messages.append({"role": "assistant", "content": raw})
                    if not attempt:
                        item["assistant"] = raw
                    if not flexible:
                        break
                    result = flexible_decode(raw, documents, options)
                    item.setdefault("decode_attempts", []).append({"assistant": raw, **asdict(result)})
                    if attempt == repairs or result.status not in ("format_error", "invalid_arguments"):
                        break
                    # No candidate is executed before all parsing and validation pass.
                    messages.append({"role": "user", "content":
                        "Format correction: no calls from your previous response were executed. "
                        + (result.detail or result.error or result.status)
                        + ". Output only the next call as [function_name(arg=value)]. "
                        "Quote string arguments and omit explanations. Use ###STOP if finished."})
                    log["repair_requests"] += 1
                if turn_log["stop_reason"] == "generation_limit":
                    break
                # Official loop checks the stop marker before decoding, from the second step on.
                if not flexible and step > 0 and "###STOP" in raw:
                    turn_log["stop_reason"] = "model_stop"
                    break
                if flexible:
                    item["decode_status"] = result.status
                    if (exploration and improve_exploration and not exploration_reminded
                            and not log["tool_calls"] and result.status == "text_only_end"
                            and raw.strip() and step + 1 < max_steps):
                        messages.append({"role": "user", "content":
                            "No tool feedback has been collected. Try one documented call using "
                            "available inputs, or explain what blocks the exploration."})
                        item["exploration_reminder"] = exploration_reminded = True
                        continue
                    if result.status != "calls":
                        turn_log["stop_reason"] = result.status
                        if result.status in ("format_error", "invalid_arguments"):
                            log["decode_errors"] += 1
                            item["decode_error"] = result.detail or result.error
                        break
                    calls = result.execution_calls()
                    item["executed_assistant"] = raw
                    item["decode_transformations"] = result.transformations
                else:
                    try:
                        calls = decode_calls(raw)
                    except Exception as e:
                        # Preserve the official turn-ending semantics.
                        log["decode_errors"] += 1
                        item["decode_error"] = str(e)
                        turn_log["stop_reason"] = "decode_error"
                        break
                item["calls"] = calls
                if not calls:
                    turn_log["stop_reason"] = "model_stop"
                    break
                item["state_before_diagnostic"] = env.state()
                results, _ = env.execute(calls)
                item["responses"] = results
                item["state_after_diagnostic"] = env.state()
                decoded_turn.append(calls)
                log["tool_calls"] += len(calls)
                log["tool_errors"] += sum(api_error(r) for r in results)
                # Upstream prompting API handlers use role=user for execution feedback.
                feedback = [{"role": "tool", "name": call, "content": response}
                            for call, response in zip(calls, results)]
                content = repr(feedback)
                if (repeat_recovery and not exploration and not reminded and step + 1 < max_steps
                        and repeated_step(turn_log["steps"])):
                    content += "\n" + RECOVERY_HINT
                    item["repeat_recovery_hint"] = reminded = True
                messages.append({"role": "user", "content": content})
            else:
                log["step_limit_hits"] += 1
                turn_log["stop_reason"] = "step_limit"
            log["decoded"].append(decoded_turn)
            log["turns"].append(turn_log)
            if turn_log["stop_reason"] in ("step_limit", "generation_limit"):
                reason = turn_log["stop_reason"]
                # Pad for the checker without exposing future user messages to the policy.
                for _ in entry["question"][turn_idx + 1:]:
                    log["decoded"].append([])
                    log["turns"].append({"query": [], "steps": [], "stop_reason": f"skipped_after_{reason}"})
                break
        log["final_state_diagnostic"] = env.state()
    log["messages"] = messages
    log["latency_seconds"] = time.monotonic() - started
    return log


def interaction_text(trajectory):
    """Match official extraction notebook: observations, no privileged state."""
    lines = [f"Environment: {', '.join(trajectory['classes'])}"]
    for turn in trajectory["turns"]:
        lines += ["Goal: " + str(message["content"]) for message in turn["query"]]
        for step in turn["steps"]:
            if "responses" in step:
                lines += [f"Step {step['step'] + 1}:", f"Assistant: {step.get('executed_assistant', step['assistant'])}",
                          "Environment: " + "\n".join(step["responses"])]
    return "\n".join(lines)
