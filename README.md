# VocalSplit

Turn down the vocals in any song, in your browser. A small neural network separates them on your device with WebGPU, and the audio never leaves it. [about.html](about.html) explains how it works.

```bash
python3 serve.py  # http://localhost:8765
```

There is nothing to build or install.

## License

[MIT](LICENSE). The network in `models/` is based on research by Roman Solovyev and others, also [MIT](models/LICENSE). The readings in `pinyin.js` are from [Unicode's data](UNICODE-LICENSE). The songs in `example/` are [CC BY-NC-SA](example/README.md).