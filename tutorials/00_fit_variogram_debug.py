import faulthandler

faulthandler.enable()

print("imported", flush=True)

import numpy as np
import gstools as gs

print("gstools imported", flush=True)

x = np.random.RandomState(19970221).rand(1000) * 100.0
y = np.random.RandomState(20011012).rand(1000) * 100.0
model = gs.Exponential(dim=2, var=2, len_scale=8)
srf = gs.SRF(model, mean=0, seed=19970221)
field = srf((x, y))
print("field generated", flush=True)

bins = np.arange(40)
bin_center, gamma = gs.vario_estimate((x, y), field, bins)
print("variogram estimated", flush=True)

fit_model = gs.Stable(dim=2)
print("stable model created", flush=True)

fit_model.fit_variogram(bin_center, gamma, nugget=False)
print("variogram fitted", flush=True)

ax = fit_model.plot(x_max=40)
print("model plotted", flush=True)

ax.scatter(bin_center, gamma)
print("scatter added", flush=True)

print(fit_model, flush=True)
