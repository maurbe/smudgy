# Turn the knobs

An interpolated value depends on every input: where the particles are, how heavy they are, which field values they carry, how much they are smoothed, and where you ask. `smudgy` returns the derivative with respect to all of them in one backward pass.

Each panel below changes one input and leaves the others alone. The solid line is the interpolated value, recomputed for every setting. The dashed line has the slope that the gradient predicts: it touches the curve at the current setting.

```{raw} html
<div class="smudgy-diff-knobs"></div>
<noscript><p>The live demo needs JavaScript.</p></noscript>
```

## What to look for

+ **Weights and fields.** The value is exactly linear in the field value, so the two lines coincide. In the weight it is not, because a heavier particle also raises the densities around it.
+ **Positions.** Moving a particle changes its smoothing length and those of its neighbours. The gradient includes this.
+ **Jumps and kinks.** Where another particle becomes the outermost neighbour, the curve can jump or bend. The gradient holds up to that point, see {ref}`the limits <limits>`.

(limits)=
## Limits

The neighbours are constants of the gradient. In an optimisation, compute the smoothing again after every step.
