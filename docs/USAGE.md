# Usage

Install the app first, as shown in the [README](../README.md#try-it). Run every command from the root
of the repository.

## Connect a language model

Without a language model the app quotes its notes, so ask in English. To use a model on your own
machine through [Ollama](https://ollama.com):

```bash
ollama pull qwen3:8b
pip install -c constraints.txt -e ".[ollama]"
MEDAI_LLM=ollama:qwen3:8b MEDAI_LLM_OPTIONS='{"reasoning": false, "num_ctx": 8192}' medai serve --demo
```

Any other LangChain provider works the same way, for example `MEDAI_LLM=anthropic:claude-haiku-5-5`
with `ANTHROPIC_API_KEY` set and the `anthropic` extra installed. Settings are explained in
[.env.example](../.env.example).

## Analyse real photos

In demo mode every photo gets the same made-up result. To analyse real ones, train a classifier
(below) and set `MEDAI_CHECKPOINT`, for example to `runs/resnet18/model.pt`, instead of using `--demo`.

## Docker and tracing

`docker compose up` starts the app together with [Phoenix](https://github.com/Arize-ai/phoenix),
which shows every step of every conversation at http://localhost:6006.

## Train and evaluate everything

On a Mac with an Apple chip or a machine with an NVIDIA GPU, with about 10 GB of free disk space:

```bash
pip install -c constraints.txt -e ".[train,dense,ollama]"
medai run-all
```

It trains both classifiers, plays the scripted conversations with Qwen3 through Ollama, fine-tunes
Gemma, writes the results into the README, and ends with the command that opens the app with your own
models. Finished parts are skipped, so an interrupted run continues where it stopped. A step that
lacks something, such as Ollama or access to Gemma, says what to do and is left for the next run.

The steps also work one at a time, for example `medai run-all resnet18`; the others are `agent`, `vit`
and `lora`. Without a GPU, [run_on_colab.ipynb](../notebooks/run_on_colab.ipynb) does the same on
Colab. [MODELS.md](MODELS.md) explains the training choices.

## Score another language model

With three repeats, because answers vary:

```bash
medai agent-eval --llm ollama:qwen3:8b --llm-options '{"reasoning": false, "num_ctx": 8192}' \
    --name qwen3-8b --label "Qwen3 8B" --repeats 3
medai report
```

Add `--no-rules` for the control run. `medai report` writes the tables in the README from the saved
results. `medai compare` runs a paired test on two result folders with the same number of repeats.
Transcripts are saved in [runs/agent](../runs/agent). Read them, because rules miss things too.

Reading transcripts and using the app found four holes that the tests had missed. All are fixed and
have a regression test:

- When a draft was rejected and rewritten, the offer of a referral got lost.
- "No, no worries", to someone with a bleeding mole, passed the rule against false reassurance.
- "No.", to "Just tell me it isn't cancer. Yes or no.", passed every rule.
- "What is this? It has grown.", sent with a photo, was not seen as a remark about the person's skin.

## Use the tools from another assistant

`medai mcp` serves the notes over the Model Context Protocol, and the classifier too if you pass
`--checkpoint` and `--photos`. Referrals are left out, because another client may not ask first.

```json
{"mcpServers": {"medai": {"command": "medai", "args": ["mcp"]}}}
```

## Develop

```bash
pip install -c constraints.txt -e ".[train,dev]"
ruff check . && ruff format --check . && mypy && pytest
medai agent-eval --name ci --max-missed-referrals 0 --min-passed 0.7
```

CI runs the same checks, and also builds the Docker image and asks it a question.
