from astropy import units as u
from astropy.time import Time, TimeDelta

from skyfield.api import load

from poliastro.bodies import Sun
from poliastro.twobody import Orbit

import numpy as np
import pandas as pd
from datetime import timedelta, datetime
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument(
    "--data_path", type=str, default="data/", help="The path to the data folder"
)
args = parser.parse_args()
DATA_PATH = args.data_path + "/astro_data/"


def string_to_col(s):
    return [
        f"{s[:2]}_X_pos_1",
        f"{s[:2]}_X_pos_2",
        f"{s[:2]}_X_pos_3",
        f"{s[:2]}_X_vel_1",
        f"{s[:2]}_X_vel_2",
        f"{s[:2]}_X_vel_3",
        f"{s[:2]}_Y_pos_1",
        f"{s[:2]}_Y_pos_2",
        f"{s[:2]}_Y_pos_3",
        f"{s[:2]}_Y_vel_1",
        f"{s[:2]}_Y_vel_2",
        f"{s[:2]}_Y_vel_3",
    ]


def generate_data(start=2000, end=2024):
    eph = load("de421.bsp")
    sun = eph["sun"]
    mercury = eph["mercury"]
    venus = eph["venus"]
    earth = eph["earth"]
    mars = eph["mars"]
    jupiter = eph["jupiter barycenter"]
    saturn = eph["saturn barycenter"]
    uranus = eph["uranus barycenter"]
    neptune = eph["neptune barycenter"]
    planets = [mercury, venus, earth, mars, jupiter, saturn, uranus, neptune]

    planet_names = [
        "mercury",
        "venus",
        "earth",
        "mars",
        "jupiter",
        "saturn",
        "uranus",
        "neptune",
    ]

    ts = load.timescale()
    start_date = datetime(start, 1, 1)
    end_date = datetime(end, 12, 31)
    time_list = []

    while start_date <= end_date:
        time = ts.utc(start_date.year, start_date.month, start_date.day, 12, 0, 0)
        time_list.append(time)
        start_date += timedelta(weeks=1)

    # time_list = [time]

    data = np.zeros([len(time_list), 12 * len(planets)])
    for i, time in enumerate(time_list):
        # Loop through the planets and print their location and velocity vector with respect to the sun
        orbits = {}
        c = 0
        for planet, name in zip(planets, planet_names):
            # Get the position and velocity of the planet relative to the sun
            pos, vel = (
                sun.at(time).observe(planet).position.km,
                sun.at(time).observe(planet).velocity.km_per_s,
            )
            data[i, c : c + 3] = pos
            data[i, c + 3 : c + 6] = vel
            c += 6
            orbits[name] = Orbit.from_vectors(Sun, pos << u.km, vel << u.km / u.s)

        # orbits["earth"].plot()

        delta = TimeDelta(30 * u.day)

        for body, orbit in orbits.items():

            future_orbit = orbit.propagate(delta)
            data[i, c : c + 3] = future_orbit.r
            data[i, c + 3 : c + 6] = future_orbit.v
            c += 6

    cols = []
    for pn in planet_names:
        cols += string_to_col(pn)

    df = pd.DataFrame(data, columns=cols)

    os.makedirs(DATA_PATH, exist_ok=True)
    df.to_csv(DATA_PATH + "/astro_data.csv", index=False)


if __name__ == "__main__":
    generate_data()
