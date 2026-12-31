---
order: 4
title: Robotic End Effector
summary: A 3D-printed gripper and a Python ordering app
cover: ../../assets/projects/robotic-end-effector/cover.jpg
coverAlt: Black and blue 3D-printed gripper with two geared jaws
date: October to December 2025
kind: First-year design project, team of four
role: Software sub-team lead
skills:
  - Python
  - System integration
  - Autodesk Inventor
  - Fusion 360
  - Gear design
  - 3D printing
  - Prototyping
video:
  file: robotic-end-effector.mp4
  poster: ../../assets/projects/robotic-end-effector/video.jpg
---

## The problem

Warehouses rely on repetitive manual handling, which adds safety risks and slows work down. Our team built a small model of an automated one: a gripper for a Quanser QArm robot arm, and a Python app that takes an order and has the arm pack it.

The gripper had to be 3D printed, weigh no more than 0.1 kg, and pick up six differently shaped objects weighing up to 0.1 kg each.

![Robot arm on a table, with a storage shelf holding six objects and a basket for finished orders](../../assets/projects/robotic-end-effector/table-setup.jpg)
*The setup: the arm moves items from the shelf to the basket.*

## My part

I led the software sub-team.

- **Wrote `main()`**, which runs the whole session: login, orders, and the sequence of the other functions.
- **Wrote `complete_order()`**, which totals the order, applies a random discount, saves the transaction to a file and prints a receipt.
- **Wrote `customer_summary()`**, which reports everything a customer has ordered.
- **Debugged and reworked `lookup_products()`**, which finds the name and price of each scanned item.

I also proposed the change that shaped the gripper, below, and made the exploded engineering drawing.

## From flat to 3D

Our first gripper was a flat, two-dimensional design. I proposed a clinch grip instead, made of separate parts in 3D. The idea was hard to get across in words, because the team had nothing to look at.

So I designed and made a prototype. Once everyone could see it, they understood the limits of the flat version, and we built from there.

![Flat gripper design with two gears and symmetrical arms](../../assets/projects/robotic-end-effector/flat-prototype.jpg) ![3D model of a gripper with two curved jaws at different heights](../../assets/projects/robotic-end-effector/clinch-prototype.jpg)
*Left: the first, flat prototype. Right: the clinch grip.*

## The final gripper

We called it the RoboGrip. A small gear drives a larger one to turn speed into torque, for a stronger grip. Two jaws spread the force evenly, and dimpled rubber tape on the contact points stops objects from slipping. The jaws are angled to line up with the arm.

![The printed gripper holding a blue bottle in front of other test objects](../../assets/projects/robotic-end-effector/gripping-bottle.jpg)
*Gripping one of the six test objects.*

![Exploded engineering drawing of the gripper with a parts list](../../assets/projects/robotic-end-effector/exploded-drawing.jpg)
*My exploded drawing, with the parts list.*

## What I learned

Code was easy to divide between us. Mechanical design was not: people worked on ideas alone, and combining them came late. A physical prototype did more for the team than any explanation, so next time I would make one earlier. I also learned that taking on more work myself does not make a team stronger.
