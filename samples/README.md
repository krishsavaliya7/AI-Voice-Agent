# Test audio

## hinglish-sample.wav

- 8.28 s, 16 kHz, mono, 16-bit PCM.
- Real human speech, Hindi and English mixed (5 English words, 14 Hindi words).
- Source: `dianavdavidson/MUCS-Hinglish`, split `test`, segment
  `103085_w5Jyq3XMbb3WwiKQ_0000` (MUCS 2021 Hindi-English code-switched corpus).
- License: CC BY 4.0. Keep this credit if you copy the file.
- Transcript as published (Devanagari):
  `लिबर ऑफिस impress में एक प्रस्तुति document बनाना और बुनियादी formatting के इस spoken tutorial में आपका स्वागत है`
- What the agent should print (romanized Hinglish, rough):
  `libre office impress mein ek prastuti document banana aur buniyadi formatting ke is spoken tutorial mein aapka swagat hai`

This is a spoken-tutorial sentence, not a banking question. It tests the ASR
side (romanized output, no Devanagari). The agent's answer will be generic.

For a banking test, speak your own line into the mic:

```bash
python client/live.py
# say: "mujhe personal loan ki jaankari chahiye"
```

### Run it

```bash
python client/live.py --file samples/hinglish-sample.wav
python client/live.py --file samples/hinglish-sample.wav --no-play
```
