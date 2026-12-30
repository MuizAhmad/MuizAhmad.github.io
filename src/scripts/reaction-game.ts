/*
 * The reaction time game, played by the same rules and timings as Muiz's Arduino sketch.
 * Kept free of the page, so it only says what the hardware would do.
 */
export type GameState = 'WAITING' | 'COUNTDOWN' | 'ANTICIPATION' | 'LIGHT_UP' | 'GAME_END';
export type Player = 1 | 2;

export interface Hardware {
  state(state: GameState): void;
  /** Red, yellow and green, by position. */
  countdown(light: 0 | 1 | 2, on: boolean): void;
  white(player: Player, on: boolean): void;
  display(value: number | null): void;
  beep(): void;
  falseStart(): void;
  won(player: Player, time: number): void;
}

/** Segment patterns for 0 to 9, from the sketch. Bits 7 to 1 are segments g, f, e, d, c, b and a. */
export const DIGITS = [
  0b01111110, 0b00001100, 0b10110110, 0b10011110, 0b11001100,
  0b11011010, 0b11111010, 0b00001110, 0b11111110, 0b11011110,
];

export function createGame(hw: Hardware) {
  let state: GameState = 'WAITING';
  let startTime = 0, timer = 0, frame = 0, flashing = false;
  const held = new Set<Player>();

  const enter = (next: GameState) => { state = next; hw.state(next); };
  const wait = (ms: number) => new Promise<void>((done) => { timer = window.setTimeout(done, ms); });

  async function countdown() {
    enter('COUNTDOWN');
    hw.white(1, false);
    hw.white(2, false);
    hw.display(null);
    for (const light of [0, 1, 2] as const) {
      hw.countdown(light, true);
      hw.beep();
      await wait(800);
      hw.countdown(light, false);
      await wait(800);
    }
    await wait(700);
    enter('ANTICIPATION');
    // A button still held down counts as a false start, as it does on the board.
    if (held.size) return falseStart();
    await wait(Math.random() * 5000);
    // Time from the frame that shows the lights, not from when it was asked for.
    frame = requestAnimationFrame(() => {
      hw.white(1, true);
      hw.white(2, true);
      enter('LIGHT_UP');
      startTime = performance.now();
      frame = requestAnimationFrame((shown) => { startTime = Math.max(startTime, shown); });
    });
  }

  function falseStart() {
    clearTimeout(timer);
    cancelAnimationFrame(frame);
    hw.falseStart();
    countdown();
  }

  async function finish(player: Player, at: number) {
    const time = Math.min(Math.max(0, Math.round(at - startTime)), 9999);
    hw.white(player === 1 ? 2 : 1, false);
    hw.beep();
    enter('GAME_END');
    hw.won(player, time);
    flashing = true;
    for (let i = 0; i < 2; i++) {
      hw.display(time);
      await wait(400);
      hw.display(null);
      await wait(600);
    }
    hw.display(time);
    flashing = false;
  }

  return {
    press(player: Player, at: number) {
      if (held.has(player)) return;
      held.add(player);
      if (state === 'WAITING' || (state === 'GAME_END' && !flashing)) countdown();
      else if (state === 'ANTICIPATION') falseStart();
      else if (state === 'LIGHT_UP') finish(player, at);
    },
    release(player: Player) { held.delete(player); },
  };
}
