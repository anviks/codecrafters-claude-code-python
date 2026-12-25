import argparse
from collections import defaultdict
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

from openai import OpenAI

from .lsp_client import LSPClient

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")
SKILLS_PATH = Path(".claude/skills/")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read and return the contents of a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path to the file to read",
                    }
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write content to a file",
            "parameters": {
                "type": "object",
                "required": ["file_path", "content"],
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path of the file to write to",
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to write to the file",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a shell command",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The command to execute",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Skill",
            "description": "Load a skill's instructions into the conversation",
            "parameters": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "The name of the skill to use",
                    },
                    "args": {
                        "type": "string",
                        "description": "Optional arguments for the skill",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "LSP",
            "description": "Returns the file, line, and character where a symbol is defined.",
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["goToDefinition", "findReferences"],
                    },
                    "filePath": {
                        "type": "string",
                        "description": "Absolute path, or a path relative to the agent's current working directory.",
                    },
                    "line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "1-based line number of the symbol.",
                    },
                    "character": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "1-based character offset in UTF-16 code units (same as character count for ASCII).",
                    },
                },
                "required": ["operation", "filePath", "line", "character"],
            },
        },
    },
]


def parse_skill(skill: str):
    """Parse skill's frontmatter into a dict and return it alongside the body's template"""
    skill_text = (SKILLS_PATH / skill / "SKILL.md").read_text()
    meta_str, _, body = skill_text.partition("\n\n")
    meta = [line.partition(":") for line in meta_str.splitlines()]

    return {k.strip(): v.strip() for k, sep, v in meta if sep}, body


def apply_skill(skill: str, args: list[str]) -> str:
    """Interpolate arguments into a skill's body and return the result"""
    _, body = parse_skill(skill)

    for i, arg in enumerate(args):
        body = body.replace(f"$ARGUMENTS[{i}]", arg).replace(f"${i}", arg)

    return body.replace("$ARGUMENTS", " ".join(args))


def run_agent_loop(client: OpenAI, messages: list[dict[str, str]]):
    try:
        lsp_client = LSPClient.from_environment()
        if lsp_client:
            print("LSP client connected", file=sys.stderr)
    except Exception as e:
        print(f"Error initializing LSP client: {e}", file=sys.stderr)
        raise

    opened_files = set()

    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=TOOLS,
        )

        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")

        choice = chat.choices[0]
        calls = choice.message.tool_calls
        messages.append(choice.message)

        if not calls:
            return choice.message.content

        for call in calls:
            if call.function.name == "Read":
                args = json.loads(call.function.arguments)
                result = Path(args["file_path"]).read_text()
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": result}
                )
            elif call.function.name == "Write":
                args = json.loads(call.function.arguments)
                Path(args["file_path"]).write_text(args["content"])
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": "Successfully wrote to file",
                    }
                )
            elif call.function.name == "Bash":
                args = json.loads(call.function.arguments)
                result = subprocess.run(
                    args["command"],
                    shell=True,
                    capture_output=True,
                    text=True,
                )
                output = result.stdout + result.stderr
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": (
                            output if output else "Command completed with no output"
                        ),
                    }
                )
            elif call.function.name == "Skill":
                args = json.loads(call.function.arguments)

                meta, _ = parse_skill(args["name"])
                body = apply_skill(
                    args["name"], args["args"].split(" ") if "args" in args else []
                )
                msg = {"role": "user", "content": body}

                if "context" in meta and meta["context"] == "fork":
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": run_agent_loop(client, [msg]),
                        }
                    )
                else:
                    messages.append(
                        {"role": "tool", "tool_call_id": call.id, "content": body}
                    )
            elif call.function.name == "LSP":
                if not lsp_client:
                    raise RuntimeError("CODECRAFTERS_LSP_URL not set")

                args = json.loads(call.function.arguments)
                file_path: Path = Path.cwd() / args["filePath"]

                if file_path not in opened_files:
                    lsp_client.call(
                        "notify",
                        {
                            "method": "textDocument/didOpen",
                            "params": {
                                "textDocument": {
                                    "uri": file_path.as_uri(),
                                    "languageId": "python",
                                    "version": 1,
                                    "text": file_path.read_text(),
                                },
                            },
                        },
                    )
                    opened_files.add(file_path)

                if args["operation"] == "goToDefinition":
                    response = lsp_client.call(
                        "request",
                        {
                            "method": "textDocument/definition",
                            "params": {
                                "textDocument": {"uri": file_path.as_uri()},
                                "position": {
                                    "line": args["line"] - 1,
                                    "character": args["character"] - 1,
                                },
                            },
                        },
                    )

                    start = response["range"]["start"]
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": f"{response["uri"].removeprefix(Path.cwd().as_uri() + '/')} at {start["line"]+1}:{start["character"]+1}",
                        }
                    )
                elif args["operation"] == "findReferences":
                    response = lsp_client.call(
                        "request",
                        {
                            "method": "textDocument/references",
                            "params": {
                                "textDocument": {"uri": file_path.as_uri()},
                                "position": {
                                    "line": args["line"] - 1,
                                    "character": args["character"] - 1,
                                },
                                "context": {"includeDeclaration": True},
                            },
                        },
                    )

                    report = defaultdict(list)
                    for location in response:
                        report[location["uri"]].append(location)

                    content = f"Found {len(response)} references across {len(report)} files:\n"

                    for uri, locations in report.items():
                        content += f"\n{uri.removeprefix(Path.cwd().as_uri() + '/')}:\n"

                        for loc in locations:
                            start = loc["range"]["start"]
                            content += (
                                f"  Line {start["line"]+1}:{start["character"]+1}\n"
                            )

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": content,
                        }
                    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    cli_args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    system_prompt = ""
    if SKILLS_PATH.exists():
        system_prompt += "You have access to the following skills:\n"
        for skill in SKILLS_PATH.iterdir():
            meta, _ = parse_skill(skill.name)
            system_prompt += f"\n- {meta['name']}: {meta['description']}"
        system_prompt += "\n\nIf a skill matches the user's request, call the Skill tool with its name and follow the instructions it returns."

    prompt: str = cli_args.p
    args = prompt.split(" ")

    messages = [
        {"role": "system", "content": system_prompt},
    ]

    is_skill = lambda x: x.startswith("/")
    if is_skill(prompt):
        skills = list(itertools.takewhile(is_skill, args))
        args = list(itertools.dropwhile(is_skill, args))

        for skill in skills:
            # Not sure what should happen here when skill has "context: fork"
            body = apply_skill(skill[1:], args)
            messages.append({"role": "user", "content": body})
    else:
        messages.append({"role": "user", "content": prompt})

    print(run_agent_loop(client, messages))


if __name__ == "__main__":
    main()
