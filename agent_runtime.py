import json
import httpx
from context_builder import build_system_prompt

# Max times the agent can call tools before stopping
MAX_TOOL_ROUNDS = 5

class AgentRuntime:
    def __init__(self, provider, model, api_key, skills, memory):
        self.provider = provider  # LLM provider (for example "gemini")
        self.model = model        # LLM to use
        self.api_key = api_key    # API key for the LLM provider
        self.skills = skills      # Skill loader instance
        self.memory = memory      # Memory store instance

    async def run(self, history, session_id, callbacks):
        # Callback to send the final response to the user (Defined in ./telegram_channel.py)
        on_token = callbacks.get("on_token")

        # Callback to notify the user when a tool is being used (Defined in ./telegram_channel.py)
        on_tool_use = callbacks.get("on_tool_use")

        # Build system prompt 
        system_prompt = build_system_prompt(self.skills.get_active_skills(), self.memory)

        # Convert session history to Gemini's contents format
        contents = self._build_gemini_contents(history)

        # Get tool definitions from all loaded skills
        tools = self.skills.get_tools()

        response = ""
        rounds = 0

        # ReAct loop that keeps going until LLM returns an answer or hits the limit
        while rounds < MAX_TOOL_ROUNDS:
            rounds += 1

            # Send context to LLM and get a result
            result = await self._call_gemini(
                system_prompt=system_prompt,
                contents=contents,
                tools=tools if tools else None,
            )

            # If the LLM wants to use tools, execute them and loop back
            if result["tool_calls"]:
                # Add the LLM's tool request to the conversation
                contents.append(result["raw_content"])

                # Run each tool and feed the results back
                for tool_call in result["tool_calls"]:
                    if on_tool_use:
                        await on_tool_use(tool_call["name"], tool_call["input"])

                    # Execute the tool through the skill loader
                    tool_result = await self.skills.execute_tool(
                        tool_call["name"],
                        tool_call["input"],
                        {"session_id": session_id, "memory": self.memory},
                    )

                    # Add tool result to conversation history so the LLM 
                    # can see it in the next round
                    if not isinstance(tool_result, dict):
                        tool_result = {"result": tool_result}

                    contents.append({
                        "role": "user",
                        "parts": [{
                            "functionResponse": {
                                "id": tool_call["id"],
                                "name": tool_call["name"],
                                "response": tool_result,
                            }
                        }],
                    })

                continue  # Start the next loop with the new tool results added

            # If no tools needed, send the final response to the user
            if result["text"]:
                if on_token:
                    await on_token(result["text"])
                response = result["text"]
            
            # Exit once we have a final non-tool response
            break  

        return response

    def _build_gemini_contents(self, history):
        role_map = {
            "assistant": "model",
            "user": "user",
        }
        contents = []

        for message in history:
            role = role_map.get(message["role"], message["role"])
            raw_content = message["content"]
            parts = []

            if isinstance(raw_content, str):
                parts.append({"text": raw_content})
            elif isinstance(raw_content, list):
                for item in raw_content:
                    if isinstance(item, dict) and "text" in item:
                        parts.append({"text": item["text"]})
                    elif isinstance(item, dict) and item.get("type") == "text":
                        parts.append({"text": item["text"]})

            if not parts:
                parts.append({"text": json.dumps(raw_content)})

            contents.append({
                "role": role,
                "parts": parts,
            })

        return contents

    # Call the Gemini generateContent API
    async def _call_gemini(self, system_prompt, contents, tools):
        body = {
            "system_instruction": {
                "parts": [{"text": system_prompt}],
            },
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": 4096,
            },
        }

        # Add tool definitions for the loaded Skills
        if tools:
            body["tools"] = [{
                "functionDeclarations": [{
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                } for t in tools]
            }]

        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )

        # Make async HTTP request to Gemini API
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                res = await client.post(
                    url,
                    headers={
                        "Content-Type": "application/json",
                        "x-goog-api-key": self.api_key,
                    },
                    json=body,
                )
        except httpx.ConnectError as e:
            raise Exception(f"Could not connect to Gemini API: {e}")
        except httpx.TimeoutException as e:
            raise Exception(f"Gemini API timed out: {e}")

        # Throw if the API returned an error
        if res.status_code != 200:
            raise Exception(f"Gemini API error ({res.status_code}): {res.text}")

        data = res.json()
        text_parts = []
        tool_calls = []
        candidate = (data.get("candidates") or [{}])[0]
        content = candidate.get("content", {})

        # Response can contain text parts, function calls, or both
        for part in content.get("parts", []):
            if "text" in part:
                text_parts.append(part["text"])
            elif "functionCall" in part:
                function_call = part["functionCall"]
                tool_calls.append({
                    "id": function_call.get("id"),
                    "name": function_call["name"],
                    "input": function_call.get("args", {}),
                })

        # Return normalized output
        return {
            "text": "".join(text_parts),
            "tool_calls": tool_calls or None,
            "raw_content": content,
        }
