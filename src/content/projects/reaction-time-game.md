---
order: 2
title: Reaction Time Game
summary: A two-player Arduino game that times responses in milliseconds
cover: ../../assets/projects/reaction-time-game/cover.jpg
coverAlt: Breadboard circuit with an Arduino and a four-digit display that reads 159
date: December 2026 to January 2027
kind: Personal project
skills:
  - Finite-state machines
  - Embedded C++
  - Shift registers
  - Display multiplexing
  - Resistor selection
  - Wokwi simulation
  - Breadboard prototyping
video:
  file: reaction-time-game.mp4
  poster: ../../assets/projects/reaction-time-game/video.jpg
  captions: reaction-time-game.vtt
links:
  - label: Open the simulation in Wokwi
    url: https://wokwi.com/projects/484424427900768257
---

## Why I built it

Your computer can add 10 to 50 ms to your score in an online reaction test, according to <a href="https://humanbenchmark.com/tests/reactiontime" target="_blank" rel="noopener">Human Benchmark<span class="sr-only"> (opens in a new tab)</span></a>. I wanted to know my true reaction time. My circuit has negligible hardware delay, and its clock is accurate to ±1 ms. Over 20 attempts I averaged 190 ms. Then my sister scored 159 ms.

![The finished circuit: an Arduino wired to a four-digit display, a shift register, LEDs, a buzzer and two buttons on a breadboard](../../assets/projects/reaction-time-game/finished-circuit.jpg)
*The finished circuit, with a button and a white LED for each player.*

## How it works

The program is a finite-state machine with five states, the same five you can watch in the game above. A round counts down through red, yellow and green, then waits a random time of up to five seconds. A press during that wait is a false start and restarts the countdown. Once the white LEDs light, the first press wins: the loser’s LED goes out, the buzzer sounds and the display shows the time.

The four digits share their segment wires. The code lights one digit at a time, for 2 ms each, fast enough that they look steady together.

I tested the design in Wokwi before building it. On the breadboard I still had to track down wrong pin mappings and upload errors.

![Wokwi simulation of the circuit, with an Arduino Uno, a four-digit display and a breadboard](../../assets/projects/reaction-time-game/wokwi-simulation.jpg)
*The simulation I checked the design in first.*

## Two decisions that mattered

|  | First design | Final design |
| --- | --- | --- |
| Arduino pins used | 19 of 20 | 15 of 20 |
| Display segment resistors | 220 Ω | 1 kΩ |
| Peak current through one digit | about 95 mA | about 21 mA |

**Fewer pins.** Driving the display directly worked, but it left one pin free. A 74HC595 shift register controls the segments with three pins and saves four.

**Safer current.** All the segments of a digit share one Arduino pin, so their currents add up. The worst case is an 8, with every segment lit. With 220 Ω resistors that would push the pin well past its maximum, so I moved the display to 1 kΩ. The separate LEDs kept 220 Ω, because each has its own pin.

![The earlier version of the circuit, with the display wired straight to the Arduino](../../assets/projects/reaction-time-game/before-shift-register.jpg)
*The first design, before the shift register.*

## What I would change

I would buy a wire stripper. I had no short wires, and the long ones cluttered the breadboard.

## Parts

| Part | Quantity | Used for |
| --- | --- | --- |
| Elegoo Uno R3 | 1 | Runs the game |
| 4-digit 7-segment display | 1 | Shows the reaction time |
| 74HC595 shift register | 1 | Drives the segments |
| Button | 2 | One per player |
| LED | 5 | Red, yellow, green and two white |
| Active buzzer | 1 | Countdown and winner |
| 1 kΩ resistor | 7 | Display segments |
| 220 Ω resistor | 5 | LEDs |
| Breadboard | 1 | 830 points, solderless |
