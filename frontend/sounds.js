// Move sounds, synthesised with the Web Audio API (no audio files).
// A move sounds like a chip set down on a wooden board; a capture adds a
// quick chip-on-chip clatter first; a promotion to king adds a soft chime.

const Sounds = (() => {
    const MUTE_KEY = 'checkers_sound_muted';
    let ctx = null;
    let noise = null;
    let muted = localStorage.getItem(MUTE_KEY) === '1';

    function audio() {
        if (!ctx) {
            const AC = window.AudioContext || window.webkitAudioContext;
            if (!AC) return null;
            ctx = new AC();
            // Half a second of white noise, reused for every click
            noise = ctx.createBuffer(1, ctx.sampleRate / 2, ctx.sampleRate);
            const d = noise.getChannelData(0);
            for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
        }
        if (ctx.state === 'suspended') ctx.resume();
        return ctx;
    }

    // Short burst of filtered noise: the building block of every click
    function burst(t, { type, freq, q = 1, gain, len }) {
        const src = ctx.createBufferSource();
        src.buffer = noise;
        const f = ctx.createBiquadFilter();
        f.type = type;
        f.frequency.value = freq;
        f.Q.value = q;
        const g = ctx.createGain();
        g.gain.setValueAtTime(gain, t);
        g.gain.exponentialRampToValueAtTime(0.001, t + len);
        src.connect(f).connect(g).connect(ctx.destination);
        src.start(t);
        src.stop(t + len + 0.01);
    }

    function tone(t, { from, to, gain, len }) {
        const o = ctx.createOscillator();
        o.type = 'sine';
        o.frequency.setValueAtTime(from, t);
        o.frequency.exponentialRampToValueAtTime(to, t + len);
        const g = ctx.createGain();
        g.gain.setValueAtTime(gain, t);
        g.gain.exponentialRampToValueAtTime(0.001, t + len);
        o.connect(g).connect(ctx.destination);
        o.start(t);
        o.stop(t + len + 0.01);
    }

    // A chip set down on a wooden board: the crisp click of the chip's hard
    // edge, a tiny ring from the chip itself, and the soft thud of the wood.
    function chipOnWood(t, gain = 0.6) {
        burst(t, { type: 'bandpass', freq: 3200, q: 1.4, gain: gain * 0.9, len: 0.012 }); // edge click
        tone(t, { from: 2700, to: 2550, gain: gain * 0.08, len: 0.03 });                  // chip ring
        burst(t, { type: 'bandpass', freq: 650, q: 1.1, gain: gain * 0.6, len: 0.045 });  // wood body
        tone(t, { from: 170, to: 95, gain: gain * 0.7, len: 0.07 });                      // board thud
    }

    // Chips knocking into each other: a few quick, bright, shrinking clicks
    function chipClatter(t, gain = 0.5) {
        [[0, 4200, 1], [0.028, 3700, 0.6], [0.05, 4500, 0.35]].forEach(([dt, f, a]) => {
            burst(t + dt, { type: 'bandpass', freq: f, q: 2.5, gain: gain * a, len: 0.01 });
            tone(t + dt, { from: f * 0.8, to: f * 0.75, gain: gain * a * 0.07, len: 0.02 });
        });
    }

    function chime(t) {
        [880, 1320].forEach((f, i) => {
            const o = ctx.createOscillator();
            o.type = 'triangle';
            o.frequency.value = f;
            const g = ctx.createGain();
            g.gain.setValueAtTime(0.0001, t + i * 0.07);
            g.gain.exponentialRampToValueAtTime(0.12, t + i * 0.07 + 0.01);
            g.gain.exponentialRampToValueAtTime(0.0001, t + i * 0.07 + 0.35);
            o.connect(g).connect(ctx.destination);
            o.start(t + i * 0.07);
            o.stop(t + i * 0.07 + 0.4);
        });
    }

    return {
        play({ captures = 0, promoted = false } = {}) {
            if (muted) return;
            const a = audio();
            if (!a) return;
            const t = a.currentTime + 0.005;
            if (captures > 0) {
                chipClatter(t, 0.55);          // the jumping chip strikes the taken one
                chipOnWood(t + 0.06, 0.65);    // then lands on the board
            } else {
                chipOnWood(t);
            }
            if (promoted) chime(t + 0.08);
        },
        isMuted: () => muted,
        setMuted(m) {
            muted = m;
            localStorage.setItem(MUTE_KEY, m ? '1' : '0');
        },
        // Browsers only allow audio after a user gesture; call on the first click
        unlock() { if (!muted) audio(); },
    };
})();
