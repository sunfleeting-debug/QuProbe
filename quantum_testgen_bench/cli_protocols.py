"""Restricted text/tool adapters for the two development CLI containers.

No remote history, multimodal inputs or server-side tools. Only expose the
local filesystem/shell subset. Preserve call ids and count the translated chat
request submitted to CSU. Buffer one upstream result before emitting events.
"""
import json
import uuid

LOCAL_TOOLS = {
    "messages": frozenset({"Bash", "Read", "Edit", "Write", "Glob", "Grep"}),
    "responses": frozenset({"exec_command", "write_stdin", "shell_command"}),
}


def text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(b, dict) and
            b.get("type") in {"text", "input_text", "output_text"} and
            isinstance(b.get("text"), str) for b in value):
        return "\n".join(b["text"] for b in value)
    raise ValueError("unsupported content")


def _tool(name, description, params):
    return dict(type="function", function=dict(name=name, description=description, parameters=params))


def _call(uid, name, arguments):
    return dict(type="function", id=uid, function=dict(name=name, arguments=arguments))


def _anthropic(body):
    messages = []
    if body.get("system"):
        messages.append(dict(role="system", content=text(body["system"])))
    for msg in body["messages"]:
        role, content = msg["role"], msg["content"]
        if role not in {"assistant", "user"}:
            raise ValueError("unsupported Messages role")
        if isinstance(content, str):
            messages.append(dict(role=role, content=content))
            continue
        parts, calls = [], []
        for block in content:
            kind = block["type"]
            if kind == "text":
                parts.append(block["text"])
            elif kind == "tool_use" and role == "assistant":
                calls.append(_call(block["id"], block["name"], json.dumps(block["input"], ensure_ascii=False)))
            elif kind == "tool_result" and role == "user":
                if parts:
                    raise ValueError("tool results must precede user text")
                value = text(block["content"])
                messages.append(dict(role="tool", tool_call_id=block["tool_use_id"],
                                     content=("Error: " if block.get("is_error") else "") + value))
            else:
                raise ValueError("unsupported Messages block")
        if parts or calls:
            m = dict(role=role, content="\n".join(parts))
            if calls:
                m["tool_calls"] = calls
            messages.append(m)
    tools = [_tool(t["name"], t.get("description", ""), t["input_schema"])
             for t in body.get("tools", []) if t.get("name") in LOCAL_TOOLS["messages"]]
    return messages, tools


def _responses(body):
    if body.get("previous_response_id") or body.get("conversation"):
        raise ValueError("server-side conversation unsupported")
    messages = []
    if body.get("instructions"):
        messages.append(dict(role="system", content=body["instructions"]))
    items = body["input"]
    if isinstance(items, str):
        items = [dict(role="user", content=items)]
    for item in items:
        kind = item.get("type", "message")
        if kind == "message":
            role = item["role"]
            if role not in {"user", "assistant", "developer", "system"}:
                raise ValueError("unsupported Responses role")
            messages.append(dict(role="system" if role == "developer" else role, content=text(item["content"])))
        elif kind == "function_call":
            call = _call(item["call_id"], item["name"], item["arguments"])
            if messages and messages[-1].get("tool_calls"):
                messages[-1]["tool_calls"].append(call)
            else:
                messages.append(dict(role="assistant", content="", tool_calls=[call]))
        elif kind == "function_call_output":
            messages.append(dict(role="tool", tool_call_id=item["call_id"], content=text(item["output"])))
        else:
            raise ValueError("unsupported Responses item")
    tools = [_tool(t["name"], t.get("description", ""), t["parameters"])
             for t in body.get("tools", []) if t.get("type") == "function"
             and t["name"] in LOCAL_TOOLS["responses"]]
    return messages, tools


def translate(protocol, body, model):
    if protocol not in LOCAL_TOOLS:
        raise ValueError("unknown protocol")
    if body.get("stream") is not True:
        raise ValueError("streaming client required")
    cap = body.get("max_tokens", body.get("max_output_tokens", 16384))
    if type(cap) is not int or cap < 1:
        raise ValueError("invalid output cap")
    if body.get("n", 1) != 1:
        raise ValueError("only one output supported")
    choice = body.get("tool_choice")
    if choice not in (None, "auto", {"type": "auto"}):
        raise ValueError("only automatic tool selection supported")
    messages, tools = (_anthropic if protocol == "messages" else _responses)(body)
    if not messages:
        raise ValueError("empty conversation")
    if body.get("tools") and not tools:
        raise ValueError("no compatible tools")
    out = dict(model=model, messages=messages, temperature=0, stream=False,
               chat_template_kwargs={"enable_thinking": False},
               max_tokens=cap)
    if tools:
        out["tools"] = tools
    return out


def _messages_events(uid, model, message, calls, usage, reason):
    yield "message_start", dict(message=dict(id=uid, type="message", role="assistant", model=model,
          content=[], stop_reason=None, stop_sequence=None,
          usage=dict(input_tokens=usage["prompt_tokens"], output_tokens=0)))
    index = 0
    if message.get("content"):
        yield "content_block_start", dict(index=index, content_block=dict(type="text", text=""))
        yield "content_block_delta", dict(index=index, delta=dict(type="text_delta", text=message["content"]))
        yield "content_block_stop", dict(index=index)
        index += 1
    for call in calls:
        f = call["function"]
        yield "content_block_start", dict(index=index, content_block=dict(type="tool_use", id=call["id"],
                                          name=f["name"], input={}))
        yield "content_block_delta", dict(index=index, delta=dict(type="input_json_delta", partial_json=f["arguments"]))
        yield "content_block_stop", dict(index=index)
        index += 1
    stop = "max_tokens" if reason == "length" else ("tool_use" if calls else "end_turn")
    yield "message_delta", dict(delta=dict(stop_reason=stop, stop_sequence=None),
                                usage=dict(output_tokens=usage["completion_tokens"]))
    yield "message_stop", {}


def _response_events(uid, model, message, calls, usage, reason):
    response = dict(id=uid, object="response", model=model, output=[], status="in_progress")
    yield "response.created", dict(response=response)
    items = []
    if message.get("content"):
        part = dict(type="output_text", text=message["content"], annotations=[])
        items.append(dict(type="message", role="assistant", id="msg_"+uid, content=[part], status="completed"))
    for call in calls:
        items.append(dict(type="function_call", id="fc_"+call["id"], call_id=call["id"],
                          status="completed", name=call["function"]["name"], arguments=call["function"]["arguments"]))
    for index, item in enumerate(items):
        is_call = item["type"] == "function_call"
        initial = dict(item, status="in_progress")
        initial["arguments" if is_call else "content"] = "" if is_call else []
        yield "response.output_item.added", dict(output_index=index, item=initial)
        if is_call:
            yield "response.function_call_arguments.delta", dict(output_index=index, item_id=item["id"], delta=item["arguments"])
        else:
            yield "response.output_text.delta", dict(output_index=index, content_index=0, item_id=item["id"],
                                                     delta=message["content"])
        yield "response.output_item.done", dict(output_index=index, item=item)
    response.update(output=items, status="completed", usage=dict(input_tokens=usage["prompt_tokens"],
                    output_tokens=usage["completion_tokens"], total_tokens=usage["total_tokens"]))
    if reason == "length":
        response.update(status="incomplete", incomplete_details={"reason":"max_output_tokens"})
    yield "response."+response["status"], dict(response=response)


def events(protocol, raw, model, *, tools=None):
    """Convert one settled response. Pass the translated tools for this exact request."""
    if protocol not in LOCAL_TOOLS:
        raise ValueError("unknown protocol")
    result = json.loads(raw)
    if len(result["choices"]) != 1:
        raise ValueError("expected exactly one completion")
    choice = result["choices"][0]
    message = choice["message"]
    reason = choice["finish_reason"]
    calls = message.get("tool_calls") or []
    if reason not in {"length", "tool_calls", "stop"} or (reason == "tool_calls" and not calls):
        raise ValueError("unexpected finish reason")
    if reason == "length":
        calls = []
    allowed = LOCAL_TOOLS[protocol]
    if tools is not None:
        allowed = allowed.intersection(t["function"]["name"] for t in tools)
    ids = set()
    for call in calls:
        uid = call.get("id")
        if not isinstance(uid, str) or not uid or uid in ids:
            raise ValueError("invalid or duplicate call id")
        ids.add(uid)
        if call.get("type", "function") != "function" or call["function"]["name"] not in allowed:
            raise ValueError("unavailable function")
        if not isinstance(json.loads(call["function"]["arguments"]), dict):
            raise ValueError("invalid function arguments")
    encode = _messages_events if protocol == "messages" else _response_events
    frames = []
    for seq, (name, fields) in enumerate(encode(uuid.uuid4().hex, model, message, calls, result["usage"], reason)):
        if protocol == "responses":
            fields["sequence_number"] = seq
        data = json.dumps(dict(type=name, **fields), ensure_ascii=False)
        frames.append(f"event: {name}\ndata: {data}\n\n")
    return "".join(frames).encode()
