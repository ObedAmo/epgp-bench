"""
Initial conditions for 2D wave equation benchmark.

Each class is callable as f(x, y), making it a drop-in for the u0_func
argument of CNFEMWave2DSolver.solve() and the B-EPGP fitting routines.
The two paper cases are PolynomialIC and MollifierIC. GaussianPulseIC
and CosineBellIC are included for exploratory use.
"""

from abc import ABC, abstractmethod

import numpy as np


class BaseIC(ABC):
    """Base class for initial conditions."""

    name: str   # subclasses set this as class or instance attribute

    @abstractmethod
    def eval(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Evaluate the initial condition at the given x and y coordinates."""
        pass

    def __call__(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Make the class instance callable, delegating to eval()."""
        return self.eval(x, y)
    
    def plot(self, resolution: int = 200):
        """Plot the initial condition on the unit square and return the figure."""
        import matplotlib.pyplot as plt
 
        x = np.linspace(0, 1, resolution)
        y = np.linspace(0, 1, resolution)
        X, Y = np.meshgrid(x, y)
        Z = self.eval(X, Y)
 
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(Z, extent=[0, 1, 0, 1], origin="lower", cmap="viridis")
        fig.colorbar(im, ax=ax)
        ax.set_title(self.plot_title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        plt.tight_layout()
        return fig

    @property
    def plot_title(self) -> str:
        return self.name
    

class PolynomialIC(BaseIC):
    """
    Smooth polynomial initial condition: u(x, y) = x(1-x)y(1-y).
 
    Satisfies homogeneous Dirichlet boundary conditions on [0,1]^2
    exactly. Used as the smooth test case in the benchmark (Table 1).
    """
    
    name = "polynomial"

    def eval(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x, y = np.asarray(x), np.asarray(y)
        u = x * (1 - x) * y * (1 - y)
        return u.item() if u.ndim == 0 else u

    @property
    def plot_title(self) -> str:
        return "Polynomial IC: u(x, y) = x(1-x)y(1-y)"
    
    def __repr__(self):
        return f"PolynomialIC()"
    

class MollifierIC(BaseIC):
    """
    Compactly supported C-infinity mollifier (Friedrichs bump function).
 
    Defined as:
        u(x, y) = exp(-R^2 / (R^2 - r^2))   for r^2 < R^2
        u(x, y) = 0                           otherwise
 
    where r^2 = (x - x0)^2 + (y - y0)^2.
 
    Vanishes smoothly to all orders at the boundary of its support.
    Used as the localized wave propagation test case in the benchmark
    (Table 1), with center (0.3, 0.7) and radius R = 0.24.
 
    Parameters
    ----------
    center : tuple of float
        Center (x0, y0) of the bump.
    radius : float
        Support radius R.
    """

    name = "mollifier"

    def __init__(
        self,
        center: tuple[float, float] = (0.3, 0.7),
        radius: float = 0.24
    ):
        self.center = center
        self.radius = radius

    def eval(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x, y = np.asarray(x), np.asarray(y)
        x0, y0 = self.center
        R = self.radius
        r2 = (x - x0) ** 2 + (y - y0) ** 2
        R2 = R ** 2

        scalar = x.ndim == 0
        r2 = np.atleast_1d(r2)
        u = np.zeros_like(r2)
        mask = r2 < R2
        u[mask] = np.exp(-R2 / (R2 - r2[mask]))
        return u.item() if scalar else u
    
    @property
    def plot_title(self) -> str:
        return f"MollifierIC(center={self.center}, radius={self.radius})"

    def __repr__(self):
        return f"MollifierIC(center={self.center}, radius={self.radius})"
    

class GaussianPulseIC(BaseIC):
    """
    Gaussian pulse with soft compact support (cutoff at cutoff_scale * sigma).
 
    Parameters
    ----------
    center : tuple of float
        Center (x0, y0) of the pulse.
    sigma : float
        Standard deviation.
    amplitude : float
        Peak amplitude.
    cutoff_scale : float
        Support radius as a multiple of sigma.
    """

    name = "gaussian_pulse"

    def __init__(
        self,
        center: tuple[float, float] = (0.5, 0.5),
        sigma: float = 0.1,
        amplitude: float = 1.0,
        cutoff_scale: float = 3.0
    ):
        self.center = center
        self.sigma = sigma
        self.amplitude = amplitude
        self.cutoff_scale = cutoff_scale
        self.cutoff_radius = cutoff_scale * sigma

    def eval(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x, y = np.asarray(x), np.asarray(y)
        x0, y0 = self.center
        r2 = (x - x0) ** 2 + (y - y0) ** 2
        values = self.amplitude * np.exp(-r2 / (2 * self.sigma ** 2))
        u = values * (np.sqrt(r2) <= self.cutoff_radius)
        return u.item() if u.ndim == 0 else u
    
    @property
    def plot_title(self) -> str:
        return f"GaussianPulseIC(center={self.center}, sigma={self.sigma})"
    
    def __repr__(self):
        return (f"GaussianPulseIC(center={self.center}, sigma={self.sigma}, " 
                f"amplitude={self.amplitude}, cutoff_scale={self.cutoff_scale})"
        )
    

class CosineBellIC(BaseIC):
    """
    Smooth cosine bell with exact compact support.
 
    Defined as:
        u(x, y) = amplitude * (cos(pi * r / radius) + 1) / 2   for r <= radius
        u(x, y) = 0                                             otherwise
 
    Parameters
    ----------
    center : tuple of float
        Center (x0, y0).
    radius : float
        Support radius.
    amplitude : float
        Peak amplitude.
    """
    name = "cosine_bell"

    def __init__(
        self,
        center: tuple[float, float] = (0.5, 0.5),
        radius: float = 0.2,
        amplitude: float = 1.0
    ):
        self.center = center
        self.radius = radius
        self.amplitude = amplitude

    def eval(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x, y = np.asarray(x), np.asarray(y)
        x0, y0 = self.center
        r = np.sqrt((x - x0) ** 2 + (y - y0) ** 2)
        u = np.zeros_like(r)
        mask = r <= self.radius
        u[mask] = self.amplitude * (np.cos(np.pi * r[mask] / self.radius) + 1) / 2
        return u.item() if u.ndim == 0 else u
    
    @property
    def plot_title(self) -> str:
        return f"CosineBellIC(center={self.center}, radius={self.radius})"
    
    def __repr__(self):
        return (f"CosineBellIC(center={self.center}, radius={self.radius}, "
                f"amplitude={self.amplitude})"
        )
    

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    poly = PolynomialIC()
    moll = MollifierIC()

    assert poly(0.0, 0.0) == 0.0, "Polynomial must vanish at corner"
    assert poly(0.5, 0.5) > 0.0, "Polynomial should be positive at center"
    assert moll(0.3, 0.7) > 0.0, "Mollifier should be positive at its center"
    assert moll(0.0, 0.0) == 0.0, "Mollifier should vanish outside support"

    x = np.linspace(0, 1, 50)
    y = np.linspace(0, 1, 50)
    X, Y = np.meshgrid(x, y)
    assert poly(X, Y).shape == X.shape
    assert moll(X, Y).shape == X.shape

    print(poly)
    print(moll)

    poly.plot()
    moll.plot()
    plt.show()
