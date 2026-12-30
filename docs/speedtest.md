# Speed test

[简体中文](zh/speedtest.md)

The speed test measures how fast the models of a config file read prompts and write replies on your machine, for one request and for
several at once. It works through the server's API, so the numbers are what a client sees.

## In the web UI

Open the **Speed test** button of the [stats page](running.md#the-stats-page). The server needs `--config`.

1. **Models:** one or more of the running configuration, each with its longest prompt. The test starts at 1K tokens and makes each
   step four times as long.
2. **Parallel requests:** any of 1 to 8. Each number is measured by itself, with that many slots.
3. **Text:** what the prompts hold, see below.
4. **What will run:** says for each model and number of requests whether the RAM is enough, and about how long all of it takes.
   Earlier tests make that time more exact.

The loaded model ends for the test and starts again after it, with its settings unchanged. Running requests end first. Until the
test is over, new ones are refused with a 503. Meanwhile the page shows the model's load, the warm-up, what each slot reads or writes, and
the speed of all slots together. **Stop** keeps what was measured, and **Continue** goes on from there later.

The results stay on this PC, in `~/.cache/qwada/speedtests`. Each test keeps the whole config with its file name, the QwAda version, the
GPU with its power limit, driver and clocks under load, the CPU, the RAM and the measurements. On Linux, the speed of the RAM can only be
read as root. The page shows the results as charts and tables, compares two tests, and exports CSV and JSON.

The best settings depend on the PC. **Tuned for this PC?** shows the command of the [config tuner](probe.md#tune-a-serving-config), which
writes the fastest ones into a new file. Test the speed with both files to see the gain.

## In the terminal

Stop the server first.

```sh
bin/qwada speedtest --config example_tuned_qwada_config.json --slots 1,4,8 --to 64K
bin/qwada speedtest --config example_tuned_qwada_config.json --model qwen4-35b-a3b=1M --text code,json --repeat 1
```

`--dry-run` prints the plan with its RAM and stops. Ctrl+C stops a test, `--continue ID` goes on with it. `--list` names the tests of this
PC, and `--show ID` prints one. The web UI shows them too. `bin/qwada speedtest --help` lists every option.

## RAM

The test may take what is free, except for 4 GiB that stay with the system, or a fixed amount if you give one. In the web UI, what the
loaded model holds counts as free, because it ends first. The free RAM is read again before each model starts.

The configuration changes only where the test needs it, and the plan names each change. Long prompts for many requests need a larger
`kv-ram-mib` or `max-context`. When the RAM is short, the conversation cache goes first and then the n-gram table moves to the SSD, which
makes long prompts slower. Prompts that do not fit even then are left out, with the amount they would need. Chats on disk, idle sleep
and idle unload are always off.

On Windows, **Free up** moves other programs' memory to the page file. [Making room in RAM](running.md#making-room-in-ram)

## The texts

| Text | Prompts | Asks for |
| --- | --- | --- |
| Prose | Wikipedia articles | an essay about them, then another |
| Code | files of Python's standard library | a new module, then unit tests |
| JSON | records with a title, author, tags and summary | new records on other subjects |
| JSON, fixed pattern | the same records | objects whose every value follows a rule |
| Your own | a text file, 32 MiB at most | a text about it |

The Wikipedia text is WikiText-2 (Merity et al., 2016, CC BY-SA). It is not part of QwAda: the page and the terminal ask before they
download it from Hugging Face, 4.7 MB. Text decides how many of the drafted tokens are right, so code and JSON are often written faster.

## The numbers

- **Tokens per request:** the prompt and the reply of each single request. A reply has up to 512 tokens for prose and 1,200 for the others.
- **Read:** the prompt tokens of all requests together, divided by the time until the last one's first token.
- **Write:** the tokens per second of all follow-up replies together, while every one of them is being written. For code and JSON only the
  answer counts, not the thinking before it.
- **Time from sending until:** all requests are sent at the same moment. **All first tokens** and **All replies done** wait for the last one.
- **Follow-up:** a second message of about 40 tokens in the same chats. The prompt and the reply before it are not read again. Its time
  also counts from sending it.

The CSV has all times in seconds.

Each prompt starts at another place of the text, so none is known to the engine. The numbers are medians of three measurements, two at 256K
and one at 1M. Before them, the GPU warms up for 40 seconds. A prompt of the model's full context is a little shorter, so that the replies fit.
