# T2 Journal

### 11/30/2026: More Schematic Wiring

_Once again, the date technically should be 12/1/2026, but I did most of the work 11/30/2026, even though I'm up at 12:15 AM right now. At this point, I'm probably just going to date entries based off of when most of the work was done so you don't have to see these disclaimers._

It's late, and I want to sleep, so I'll keep this short. Today with the help of Claude I basically worked on Sheets 2-3 of the larger schematic, which had 3V3 rail wiring and ESP32 module wiring. I also used Claude to find component candidates for the schematic, which I verified were in stock at JLCPCB, and added them into the schematic as well. Right now, the audio input schematic is a work in progress. Should be done by tomorrow.

Shout out Claude for spotting all my schematic errors so far and telling me how to fix them.

**Total time spent: 3.5h**

![ESP32 schematic wiring](assets/t2_schem_3.png)
![Power rail schematic wiring](assets/t2_schem_2.png)

### 11/29/2026: Start!

_The date technically should be 11/30/2026, since I'm up at 12:55 AM right now on 11/30/2026 writing this and finished my work on 11/30, but most of the work was from 11/29. Oh well._

Hi! I'm back again, journaling and building what I'm currently calling T2 (Tesseract 2). The name could (probably will) change, but I can't think of anything better right now, so we are just gonna roll with it. Honestly I probably should have updated the old Tesseract journal by now (I built it, but never described any of the build process in that JOURNAL.md), but rather than do that, I'm starting something new here with T2.

Now, you might be wondering, what is T2 improving on from T1 (what I will refer to the original Tesseract as from here on out). While T1 was fun and ultimately a window into what Tesseract(s?) could be, it was unsustainable to make, to say the least. It took way too long to assemble, and solder, and cost too much.

With T2, I basically want to make a version of T1 that I'm able to distribute to others without incinerating my wallet or having a price of hundreds of dollars. This means that naturally there will be some sacrifices from T1. Right now, the main sacrifices that I've already decided on are:

1. No display, period
2. No Raspberry Pi Zero 2W

By removing those components, I can still get the core functionality of T1 (talking to your agent), while still keeping the price and assembly time reasonable.

Now, with all that introduction out of the way, let's talk about what I did today:

- Came up with the top-down design of what I want T2 to look like (in the eventual enclosure) from above, and I sketched it out on a cardboard coaster while I was at a restaurant. The pill-shaped lines are going to be diffused LED strips, and the circles will be buttons.
- Used AI to help research components and I verified that they were all in stock at JLCPCB. The parts could still change, but T2 at the core is going to use an ESP32-S3-WROOM-1-N16R8 module so that it is cheaper than a Pi Zero 2W, can be assembled directly onto the board, and boots almost instantly.
- Started on the PCB schematic in KiCad, and finished the USB C power input section of it (see the screenshot)
- Created this GitHub repo to start tracking project files

In a few days I should have the schematic finished, the board routed, and everything sent off to JLCPCB, so that I have enough time left for testing and getting ready for Demo Day. Like T1, T2 is being built for a program (SideQuest Sundays by Horowitz Andressen Academy), where Demo Day is 12/20. Hopefully the PCB works successfully before then!

I'm tired now, it's 1:10 AM. Good night.

**Total time spent: 3h**

![Sketch of T2 on a coaster](assets/sketch.jpeg)
![First schematic picture](assets/t2_schem_1.png)
