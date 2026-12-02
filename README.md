# Agentic AI Full Course: Build AI Agents with Python & AWS Bedrock

The code for the **SysPotter** course on building AI agents in Python with Amazon Bedrock. Each lesson has an article, a video and a folder here with working code and tests. The full course is at **[syspotter.com/courses/agentic-ai-full-course](https://www.syspotter.com/courses/agentic-ai-full-course)**. Watch the videos in the **[YouTube playlist](https://www.youtube.com/playlist?list=PLCLIzrFzrs8Y)**.

You start with the agent loop, then add tools, MCP, memory, RAG, workflows, planning, multi-agent systems, safety, evaluation, cost control, a framework-free agent, the main frameworks, and deployment on Bedrock AgentCore.

## Lessons

| #   | Lesson                                                                                     | Folder                                           |
| --- | ------------------------------------------------------------------------------------------ | ------------------------------------------------ |
| 1   | What Is an AI Agent? Chatbot vs Workflow vs Agent                                          | [`01-what-is-an-agent`](01-what-is-an-agent)     |
| 2   | LLMs, Just Enough: Tokens, Context, Temperature, Hallucination                             | [`02-llm-basics`](02-llm-basics)                 |
| 3   | Your First Call: Amazon Bedrock and the Converse API in Python                             | [`03-first-call-bedrock`](03-first-call-bedrock) |
| 4   | Prompting for Agents: System Prompts and Structured Output                                 | [`04-prompting`](04-prompting)                   |
| 5   | The Agent Loop: Think, Act, Observe (ReAct) on Bedrock                                     | [`05-agent-loop-bedrock`](05-agent-loop-bedrock) |
| 6   | Tool Calling: Bedrock Tool Use in Python                                                   | [`06-tool-calling-code`](06-tool-calling-code)   |
| 7   | MCP: Connecting Agents to Any Tool                                                         | [`07-mcp`](07-mcp)                               |
| 8   | Memory and Context Engineering: Short-Term and Long-Term Memory                            | [`08-memory`](08-memory)                         |
| 9   | RAG: Retrieval-Augmented Generation and Bedrock Knowledge Bases                            | [`09-rag`](09-rag)                               |
| 10  | Workflows vs Agents: Chaining, Routing, Parallel, Orchestrator                             | [`10-workflows`](10-workflows)                   |
| 11  | Planning and Reflection: Making Agents Plan and Check Their Work                           | [`11-planning`](11-planning)                     |
| 12  | Multi-Agent Systems: Orchestrator, Workers and Handoffs                                    | [`12-multi-agent`](12-multi-agent)               |
| 13  | Safety: Bedrock Guardrails, Permissions, Prompt Injection, Human in the Loop               | [`13-safety`](13-safety)                         |
| 14  | Evaluation and Observability: Tracing and CloudWatch                                       | [`14-eval`](14-eval)                             |
| 15  | Cost, Latency and Reliability: Prompt Caching, Routing, Batch, Retries                     | [`15-cost`](15-cost)                             |
| 16  | Build an Agent From Scratch: Plain Python and boto3, No Framework                          | [`16-agent-from-scratch`](16-agent-from-scratch) |
| 17  | Agent Frameworks Compared: Strands, LangGraph, CrewAI, OpenAI Agents SDK, Claude Agent SDK | [`17-frameworks`](17-frameworks)                 |
| 18  | Deploy to Production: Bedrock AgentCore                                                    | [`18-deploy`](18-deploy)                         |

## What you need

- **Python 3.10 or newer.**
- **An AWS account** with Amazon Bedrock available in your region, and a way to sign in: a Bedrock API key for experiments, or normal AWS credentials (single sign-on or an IAM role) for real applications. Lesson 3 explains each option.
- **Model access** to at least one model. Lesson 3 explains how to find the right model ID for your region.
- Lesson-specific extras are listed below.

## Setup

Every lesson folder is self-contained. Create one virtual environment, then install the requirements of the lesson you are working on:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
cd 03-first-call-bedrock
pip install -r requirements.txt    # if the folder has one; otherwise: pip install boto3
```

### Settings

The code reads its settings from environment variables. Copy `.env.example` to `.env`, fill it in, and load it into your terminal before you run a script:

```bash
cp .env.example .env
set -a; source .env; set +a
```

| Variable                   | Meaning                                                                                                             |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `AWS_REGION`               | The region you call Bedrock in                                                                                      |
| `MODEL_ID`                 | The model or inference profile ID, for example `global.anthropic.claude-haiku-5-5` or `apac.amazon.nova-micro-v1:0` |
| `AWS_BEARER_TOKEN_BEDROCK` | A Bedrock API key, if you use one                                                                                   |

Some lessons use more variables, such as `KB_ID` (lesson 9), `GUARDRAIL_ID` and `GUARDRAIL_VERSION` (lesson 13), `SMALL_MODEL_ID`, `BIG_MODEL_ID` and `FALLBACK_MODEL_ID` (lesson 15). Each lesson's article says when you need them.

The variables last only for that terminal window. Open a new window and load the file again.

> **Never paste keys into code and never commit `.env`.** It is already in `.gitignore`. If a key was ever committed or shared, delete it in the console and create a new one.

### Models and settings

Model IDs and availability change over time, so check the Bedrock console for the current list in your region. The code sets `temperature` in many places. Some newer Claude models, including Claude Haiku 5.5, ask you to leave `temperature`, top-p and top-k out of the request, while Amazon Nova models accept them. If your model rejects the setting, remove that one line. The articles explain this where it matters.

## Running the code

Each lesson article tells you which command to run and shows the output exactly as printed. The wording of a model's answer is different on every run.

```bash
python3 bedrock_chat.py      # lesson 3
python3 triage.py            # lesson 4
python3 agent.py             # lesson 5
```

## Tests

Every lesson has a `tests` folder. The tests come in two groups:

- **Pure tests** run without AWS, so you can run them anywhere, at no cost.
- **Live tests** call Bedrock and only run when you set `RUN_LIVE=1`. They use your account and cost a small amount.

```bash
python3 -m unittest discover -s tests -v     # or: python3 -m pytest tests
RUN_LIVE=1 python3 -m unittest discover -s tests -v
```

Each lesson article names which runner it uses and how many tests there are.

## Extras by lesson

| Lesson        | What else you need                                                                                                                              |
| ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| 7 MCP         | `pip install -r requirements.txt` (pins MCP SDK version 2)                                                                                      |
| 9 RAG         | For the managed way: an S3 bucket and a Bedrock knowledge base, plus IAM credentials with `bedrock:Retrieve` (a Bedrock API key cannot call it) |
| 13 Safety     | A guardrail created with `create_guardrail.py`. `InvokeGuardrailChecks` is offered only in some regions, so set `GUARDRAIL_CHECKS_REGION`       |
| 17 Frameworks | A separate virtual environment is a good idea: it installs Strands Agents, LangChain and LangGraph                                              |
| 18 Deploy     | Node.js 20.12 or newer, `uv`, the AgentCore CLI (`@aws/agentcore`), and an AWS identity that can deploy through CloudFormation and IAM          |

## Cost and cleanup

Experiments are cheap, but a loop with a bug is not. Before you start:

- Set up an **AWS Budgets** alert.
- Delete what you create when you finish a lesson: the **guardrail** from lesson 13, the **knowledge base and its buckets** from lesson 9, and the **AgentCore deployment** from lesson 18 (`agentcore remove all --yes`, then `agentcore deploy --yes`).
- Use a limited IAM user for day-to-day work. Keep administrator or root credentials for short, one-off tasks such as a deployment, and never use root credentials for the code in these lessons.

## Repository layout

```text
.
├── README.md
├── .env.example
├── .gitignore
├── 01-what-is-an-agent/
├── 02-llm-basics/
├── ...
└── 18-deploy/
    ├── *.py
    ├── requirements.txt     (some lessons)
    └── tests/
```

## Sources and further reading

- [Amazon Bedrock User Guide](https://docs.aws.amazon.com/bedrock/latest/userguide/)
- [Amazon Bedrock AgentCore Developer Guide](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/)
- [Anthropic, Building effective agents](https://www.anthropic.com/research/building-effective-agents)
- [Model Context Protocol](https://modelcontextprotocol.io)

## About

Made by Nagesh Kumar at **[SysPotter](https://www.syspotter.com)**. Course page: [Agentic AI Full Course](https://www.syspotter.com/courses/agentic-ai-full-course). Videos: [YouTube playlist](https://www.youtube.com/playlist?list=PLCLIzrFzrs8Y). Questions and corrections are welcome: open an issue on this repository.
