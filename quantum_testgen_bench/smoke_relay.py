import json
from agent_relay import relay
from token_guard import Guard
from run_exp1_v3_baselines import run_B6_deepseek_harness

def send(body):
    print("mock received",body["model"],len(body["messages"]),len(body.get("tools",[])),flush=True)
    chunk = dict(id="chatcmpl-demo",object="chat.completion.chunk",created=1,model="DeepSeek")
    if not body.get("stream"):
        return json.dumps(dict(chunk, choices=[dict(index=0,message=dict(role="assistant",content="OK"),finish_reason="stop")],usage=dict(prompt_tokens=350,completion_tokens=2,total_tokens=352))).encode()
    def frame(delta, stop=None):
        return dict(chunk, choices=[dict(index=0, delta=delta, finish_reason=stop)])
    frames = [frame({"role":"assistant","content":"OK"}),frame({},"stop"),
              dict(chunk,choices=[],usage=dict(prompt_tokens=350,completion_tokens=2,total_tokens=352))]
    return ("".join("data: "+json.dumps(x)+"\n\n" for x in frames)+"data: [DONE]\n\n").encode()

if __name__ == "__main__":
    g=Guard(200000)
    with relay(g,"DeepSeek",send) as (port,key):
        _,m=run_B6_deepseek_harness("def f(): return 1","qutip.entropy","quprobe-local/qutip:agents",key,
                                    timeout_sec=45,relay_port=port,relay_model="DeepSeek")
        print(m["rc"],m["stderr_tail"].replace(key,"..."),m["stdout_tail"].replace(key,"...")[-220:])
    print(g.audit(352))

