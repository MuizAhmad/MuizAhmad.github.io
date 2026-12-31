---
order: 1
title: Sequential Logic FSM
summary: A nine-state machine built from flip-flops and logic gates
cover: ../../assets/projects/sequential-logic-fsm/cover.jpg
coverAlt: Breadboard full of colour-coded wires, with a seven-segment display showing the digit 4
date: November to December 2026
kind: ENGPHYS 2E04 design project, solo
skills:
  - Finite-state machine design
  - JK flip-flops
  - Karnaugh maps
  - Logic minimization
  - NI Multisim
  - Timing analysis
  - Breadboard debugging
video:
  file: sequential-logic-fsm.mp4
  poster: ../../assets/projects/sequential-logic-fsm/video.jpg
  captions: sequential-logic-fsm.vtt
---

![The finished breadboard, with a seven-segment display showing the digit 4](../../assets/projects/sequential-logic-fsm/cover.jpg)
*The finished build. There is no microcontroller and no code, only flip-flops, gates and a display decoder.*

## The problem

The circuit steps a seven-segment display through a 9-digit number, one digit per clock pulse, and repeats for as long as it has power. The goal was to do it with as few chips as practical.

The catch is that some digits repeat. The digit on the display is not enough to tell the circuit what comes next, so it also has to remember which repeat it is on.

## How it works

Five JK flip-flops hold the state. Three bits store the digit, and two counter bits tell the repeats apart. Five bits allow 32 states and the design uses nine, which leaves 23 that should never occur.

I wrote an excitation table for every transition, then used Karnaugh maps to reduce it to a small expression for each flip-flop input. The 23 unused states count as “don’t care”, which gave me more room to simplify.

![Karnaugh map for one flip-flop input, with two coloured groups of eight cells](../../assets/projects/sequential-logic-fsm/k-map.jpg)
*The map for one of the inputs, J3. Each coloured group becomes one term.*

## Cutting a chip

|  | AND and OR gates | With XOR gates |
| --- | --- | --- |
| Gates | 9 | 8 |
| Gate chips | 3 | 2 |

The simplified expressions needed nine gates on three chips. I noticed that swapping OR for XOR only changes the result in states the circuit never enters. Two inputs could then share an XOR gate, and everything fit on two chips.

Two is also the minimum for this design. The five J inputs are five different functions, so they need at least five gates, and one chip holds four.

![The complete circuit in NI Multisim: five flip-flops, eight gates, a decoder and a display](../../assets/projects/sequential-logic-fsm/multisim-circuit.jpg)
*The full circuit in NI Multisim. I checked its timing with the logic analyzer before building it.*

## Two details that could have broken it

**Inverted inputs.** The 74HC109 flip-flops in the lab have an active-low K input, so every K value from my table had to be wired as its opposite.

**Starting in the right place.** The circuit can power up in any of its 32 states. A reset switch drives the flip-flops’ preset and clear inputs, which forces the first state without waiting for the clock.

## Debugging the real thing

On a breadboard, every wire is a chance to be off by one pin, and nothing tells you which. At one point the display sat on 0 and sometimes flashed a 7 at power-up. I worked back through the circuit one connection at a time, checking each against the datasheet and not against what I thought I had wired.

The 7 turned out to be an unused state that the circuit recovers from on its own. I only knew that because I had checked the unused states on paper first.

![Close-up of the breadboard with red, yellow, green, blue and black jumper wires](../../assets/projects/sequential-logic-fsm/wiring.jpg)
*Colour-coded wires kept the connections traceable.*

## What I took from it

Checking each connection against the datasheet beats guessing. And the simulation alone was not enough for me: seeing the real display step through the number and loop was the highlight of my semester.

## Parts

| Part | Quantity | Used for |
| --- | --- | --- |
| 74HC109 dual JK flip-flop | 3 | Holds the five state bits |
| 74HC86 quad XOR gate | 1 | Next-state logic |
| 74HC08 quad AND gate | 1 | Next-state logic |
| 74HC4511 decoder | 1 | Drives the display |
| 7-segment display | 1 | Common cathode |
| 470 Ω resistor | 7 | Display segments |
| Breadboard | 1 | 830 points, solderless |
