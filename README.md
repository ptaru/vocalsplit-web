# VocalSplit

Turn down the vocals in any song, in your browser. A small neural network separates them on your device with WebGPU, and the audio never leaves it.

It also finds lyrics on [LRCLIB](https://lrclib.net) by title and artist, and WordSync, a second small network, listens to the separated vocals to highlight each word as it is sung.

```bash
python3 serve.py  # http://localhost:8765
```

There is nothing to build or install.

## License

[MIT](LICENSE). The vocal separation network, `models/separator.bin`, is based on research by Roman Solovyev and others, also [MIT](models/LICENSE). WordSync, `models/wordsync.bin`, is based on [CavaAlign](https://huggingface.co/cava-reader/cavaalign-v1) by Cava Reader, and is [AGPL-3.0-or-later](models/WORDSYNC-LICENSE), not MIT ([what was changed](models/WORDSYNC-NOTICE)). The readings in `pinyin.js` are from [Unicode's data](UNICODE-LICENSE). The songs in `example/` are [CC BY-NC-SA](example/README.md).