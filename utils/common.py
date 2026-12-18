"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - shared utilities (imported by the section scripts; no code is repeated in the parts)
Student ID: 223102401    Full Name: Salma Abdelhamid
Student ID: 223104903    Full Name: Mariam Mahmoud
Student ID: 223106159    Full Name: Farah Mohamed

Common helpers: seed, logging and saving of result tables.
"""
import os

SEED = 425                                   # fixed random seed of the assignment


def make_logger(lines, flush=False):
    """Return a log(*args) function that prints a line and appends it to the list `lines`."""
    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=flush)
        lines.append(s)
    return log


def save_csv(df, out_dir, name):
    """Write a DataFrame to out_dir/name without the index."""
    df.to_csv(os.path.join(out_dir, name), index=False)
