# VocalSplit

Turn down the vocals in any song, in your browser. A small neural network separates them on your device with WebGPU, and the audio never leaves it.

It also shows the lyrics in a file's tags, or finds them on [LRCLIB](https://lrclib.net) by title and artist, and WordSync, a second small network, listens to the separated vocals to highlight each word as it is sung.

```bash
python3 serve.py  # http://localhost:8765
```

There is nothing to build or install.

## License

- **Code:** [Apache 2.0](LICENSE)
- **Vocal separation network** (`models/vocalsplit.weightpack`): [Apache 2.0](models/VOCALSPLIT-LICENSE)
- **WordSync** (`models/wordsync.weightpack`): [Apache 2.0](models/WORDSYNC-LICENSE)
- **Readings in `pinyin.js`:** from [Unicode's data](UNICODE-LICENSE)
- **Songs in `example/`:** [CC BY-NC-SA](example/README.md)
