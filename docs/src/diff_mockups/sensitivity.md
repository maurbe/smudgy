# Who matters?

Pick one number that `smudgy` computes, for example the mass in one cell of a map. The gradient tells you how much each particle influences it, and in which direction.

```{raw} html
<div class="smudgy-diff-sensitivity"></div>
<noscript><p>The live demo needs JavaScript.</p></noscript>
```

## What to look for

+ **Positions.** An arrow shows the direction in which to move a particle to raise the result, and its length how strongly.
+ **Total or frozen.** Switch on `freeze_smoothing`: particles that only act through the smoothing of others lose their arrows.
+ **Fields.** A field value only matters if the kernel of its particle reaches the probe.
