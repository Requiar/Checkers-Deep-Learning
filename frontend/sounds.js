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

    // A capture: one hard, bright clack (piece striking piece), with a short
    // hollow ring and a little rattle as the captured piece is knocked away.
    function clack(t) {
        // Sharp, bright transient
        const src = ctx.createBufferSource();
        src.buffer = noise;
        const hp = ctx.createBiquadFilter();
        hp.type = 'highpass';
        hp.frequency.value = 2500;
        const peak = ctx.createBiquadFilter();
        peak.type = 'peaking';
        peak.frequency.value = 4200;
        peak.gain.value = 9;
        const g = ctx.createGain();
        g.gain.setValueAtTime(0.9, t);
        g.gain.exponentialRampToValueAtTime(0.001, t + 0.035);
        src.connect(hp).connect(peak).connect(g).connect(ctx.destination);
        src.start(t);
        src.stop(t + 0.04);

        // Hollow ring: two inharmonic partials, much higher than the move's thump
        [[920, 0.22], [1490, 0.12]].forEach(([f, a]) => {
            const o = ctx.createOscillator();
            o.type = 'triangle';
            o.frequency.setValueAtTime(f, t);
            o.frequency.exponentialRampToValueAtTime(f * 0.94, t + 0.12);
            const og = ctx.createGain();
            og.gain.setValueAtTime(a, t);
            og.gain.exponentialRampToValueAtTime(0.001, t + 0.13);
            o.connect(og).connect(ctx.destination);
            o.start(t);
            o.stop(t + 0.14);
        });

        // Rattle: a few tiny quiet ticks trailing off
        [0.045, 0.075, 0.1].forEach((dt, i) => {
            const r = ctx.createBufferSource();
            r.buffer = noise;
            const bp = ctx.createBiquadFilter();
            bp.type = 'bandpass';
            bp.frequency.value = 3000 - i * 400;
            bp.Q.value = 3;
            const rg = ctx.createGain();
            rg.gain.setValueAtTime(0.18 / (i + 1), t + dt);
            rg.gain.exponentialRampToValueAtTime(0.001, t + dt + 0.015);
            r.connect(bp).connect(rg).connect(ctx.destination);
            r.start(t + dt);
            r.stop(t + dt + 0.02);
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
