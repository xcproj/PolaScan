<img src="images/icon.webp" width="96" alt="">

# PolaScan

**Scans a handful of Polaroids at once.** Free, for Windows.

### [Download PolaScan 1.0.1](https://github.com/xcproj/polascan/releases/latest)

![Polaroids passing under a light, crooked on one side and straight on the other](images/straighten.webp)

## Any way round

I designed it and Claude wrote the code. I had 147 Polaroids to scan, and straightening and cropping every one by hand takes forever.

So now I put a handful on the glass, any way round, and press Scan. It finds each one, turns it upright and saves it.

![Six Polaroids on a scanner. A light goes down the glass, each one is found, and they turn upright into two neat rows](images/scan.webp)

These are my real Polaroids.

## One button

There's one big button, and it always says what to do next. It's blue when it's ready, green when it's time to swap the photos, orange when it wants you to check something and red when something's wrong. It chimes too, so you don't have to watch it.

![The PolaScan window, with six Polaroids found on one scan and a green panel that says to swap the photos](images/window.webp)

If something looks off, you get to check it before it's saved. Drag a corner to fix it, skip one, or add one it missed.

![Checking a scan in the dark theme, where every Polaroid has corners you can drag](images/review.webp)

## So much dust

Polaroids are dust magnets. PolaScan fills each speck with what's right around it, and nothing gets made up. Across my 147 it filled 32,494 of them.

There's dust inside the scanner too, and that leaves a thin line down the whole scan. It takes that off as well.

![A line moves across a dusty scan and the specks disappear behind it](images/dust.webp)

## Two of each

Every Polaroid is saved twice, once with its frame and once without.

| With the frame | Without it |
| :---: | :---: |
| <img src="images/frame-086.webp" width="380" alt="A Polaroid of trees by a lake, with its white frame"> | <img src="images/photo-086.webp" width="380" alt="The same picture without the frame"> |

## In order

Polaroids don't know what day it is. So at the end you drag them into the order things happened and write a note on any you like. When you save copies for your phone, they stay in that order.

![The arrange window, with Polaroids in order and a day and note for each](images/arrange.webp)

## Yours too

1. [Download the zip](https://github.com/xcproj/polascan/releases/latest) and unpack it.
2. Open `PolaScan.exe`.
3. Windows may say it protected your PC, because the app isn't signed. If you're happy to go on, choose **More info**, then **Run anyway**.

You need Windows and a flatbed scanner. If you'd rather scan with another app, choose **Folder** and PolaScan picks up new scans as they're saved.

No scanner? Choose **Demo**. It comes with a few of my Polaroids to try it on.

It works with Polaroid 600, i-Type, SX-70 and Go, and Instax Mini, Square and Wide. Everything stays on your computer.

---

## The code

It's all here. You need [Python](https://www.python.org) 3.10 or newer.

```powershell
git clone https://github.com/xcproj/polascan
cd polascan
python -m venv .venv
.\.venv\Scripts\python -m pip install -e .
.\.venv\Scripts\pythonw PolaScan.pyw
```

[How it works](docs/how-it-works.md) explains how Polaroids are found and cleaned, and [CONTRIBUTING.md](CONTRIBUTING.md) has the layout, the tests and the house rules.

## Licence

PolaScan is open source under the [MIT licence](LICENSE), so you can use it, change it and share it.

That doesn't include the photos. The Polaroids in the demo and in these pictures are mine and [aren't covered by the licence](images/LICENSE.md), so please don't use them elsewhere.

<sub>The font is Allo by Josh Puckett. Licences for everything PolaScan is built with are in the download. Polaroid and Instax are trademarks of their owners, and PolaScan has nothing to do with them.</sub>
