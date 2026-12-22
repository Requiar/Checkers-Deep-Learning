// Move sounds, synthesised with the Web Audio API (no audio files).
// A move is a short wooden "tock"; a capture is a sharper double knock;
// a promotion to king adds a soft chime.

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

    // One knock of wood on wood: a filtered noise click plus a low body thump
    function knock(t, { gain = 0.5, pitch = 1 } = {}) {
        const src = ctx.createBufferSource();
        src.buffer = noise;
        const band = ctx.createBiquadFilter();
        band.type = 'bandpass';
        band.frequency.value = 1700 * pitch;
        band.Q.value = 1.2;
        const g = ctx.createGain();
        g.gain.setValueAtTime(gain, t);
        g.gain.exponentialRampToValueAtTime(0.001, t + 0.05);
        src.connect(band).connect(g).connect(ctx.destination);
        src.start(t);
        src.stop(t + 0.06);

        const body = ctx.createOscillator();
        body.type = 'sine';
        body.frequency.setValueAtTime(210 * pitch, t);
        body.frequency.exponentialRampToValueAtTime(120 * pitch, t + 0.08);
        const bg = ctx.createGain();
        bg.gain.setValueAtTime(gain * 0.9, t);
        bg.gain.exponentialRampToValueAtTime(0.001, t + 0.09);
        body.connect(bg).connect(ctx.destination);
        body.start(t);
        body.stop(t + 0.1);
    }

    // A capture: a wood-block "clok". Wood rings at a few low-mid modes
    // that die out within a few hundredths of a second, so no long ring and
    // no high hiss. A second, duller knock follows as the taken piece is hit.
    function woodHit(t, { gain, modes, thump, decay }) {
        // Contact click, kept in the wood's range (no bright hiss)
        const src = ctx.createBufferSource();
        src.buffer = noise;
        const lp = ctx.createBiquadFilter();
        lp.type = 'lowpass';
        lp.frequency.value = 2600;
        const bp = ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.frequency.value = modes[0] * 1.6;
        bp.Q.value = 2;
        const g = ctx.createGain();
        g.gain.setValueAtTime(gain * 0.8, t);
        g.gain.exponentialRampToValueAtTime(0.001, t + 0.02);
        src.connect(lp).connect(bp).connect(g).connect(ctx.destination);
        src.start(t);
        src.stop(t + 0.03);

        // Hollow body: sine modes with fast, wood-like damping
        modes.forEach((f, k) => {
            const o = ctx.createOscillator();
            o.type = 'sine';
            o.frequency.setValueAtTime(f * 1.03, t);
            o.frequency.exponentialRampToValueAtTime(f, t + 0.02);
            const og = ctx.createGain();
            og.gain.setValueAtTime(gain / (k + 1.5), t);
            og.gain.exponentialRampToValueAtTime(0.001, t + decay / (k + 1));
            o.connect(og).connect(ctx.destination);
            o.start(t);
            o.stop(t + decay + 0.01);
        });

        // Low thump of the board underneath
        const b = ctx.createOscillator();
        b.type = 'sine';
        b.frequency.setValueAtTime(thump, t);
        b.frequency.exponentialRampToValueAtTime(thump * 0.6, t + 0.06);
        const bg = ctx.createGain();
        bg.gain.setValueAtTime(gain * 0.7, t);
        bg.gain.exponentialRampToValueAtTime(0.001, t + 0.07);
        b.connect(bg).connect(ctx.destination);
        b.start(t);
        b.stop(t + 0.08);
    }

    function clack(t) {
        woodHit(t, { gain: 0.75, modes: [780, 1290, 2050], thump: 170, decay: 0.07 });
        woodHit(t + 0.055, { gain: 0.3, modes: [560, 930], thump: 130, decay: 0.05 });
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
            if (captures > 0) clack(t);
            else knock(t);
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
