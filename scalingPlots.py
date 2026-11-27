#!/usr/bin/env python

import sys,os
import numpy as np
import matplotlib.pyplot as plt
import argparse

import sys, os

import numpy as np
import matplotlib.pyplot as plt
import argparse


frames=[
        {"x":"train_N",
         "y":["best_loss","EEC_chi2_dof","lund_mean_diff"],
         "inputs":{
            "MDN":["models/full_MDN_relvec_ml_cond/arguments.txt","models/scale_MDN_N1000000_E256/arguments.txt","models/scale_MDN_N100000_E256/arguments.txt","models/scale_MDN_N10000_E256/arguments.txt"],
            "Tree":["models/full_LT_cond/arguments.txt","models/scale_LT_N1000000_E256/arguments.txt","models/scale_LT_N100000_E256/arguments.txt","models/scale_LT_N10000_E256/arguments.txt"],
            #"VQVAE":["models/full_VQVAE_relvec/arguments.txt","models/scale_VQVAE_N1000000_E256/arguments.txt","models/scale_VQVAE_N100000_E256/arguments.txt","models/scale_VQVAE_N10000_E256/arguments.txt"],
          },
          "name":"N",
        },
        {"x":"model_paramaters",
         "y":["best_loss","EEC_chi2_dof","lund_mean_diff"],
         "inputs":{
             "MDN":["models/scale_MDN_N1000000_E64/arguments.txt","models/scale_MDN_N1000000_E128/arguments.txt","models/scale_MDN_N1000000_E256/arguments.txt","models/scale_MDN_N1000000_E516/arguments.txt"],
             "Tree":["models/scale_LT_N1000000_E64/arguments.txt","models/scale_LT_N1000000_E128/arguments.txt","models/scale_LT_N1000000_E256/arguments.txt","models/scale_LT_N1000000_E516/arguments.txt"],
             #"VQVAE":["models/scale_VQVAE_N1000000_E64/arguments.txt","models/scale_VQVAE_N1000000_E128/arguments.txt","models/scale_VQVAE_N1000000_E256/arguments.txt","models/scale_VQVAE_N1000000_E516/arguments.txt"],
          },
          "name":"param",
        },
      ]

def import_results(filename):
    results={"filename":filename}

    with open(filename) as file:
        for line in file:
            line=line.rstrip()
            if line=="" or "#" in line: continue

            unpack=line.split()
            variable=unpack[0]
            value=" ".join(unpack[1:])

            if value.isdigit(): # leave ints the same
                value=int(value)
            elif value.replace('.','',1).isdigit(): # check if float
                value=float(value)

            results[variable]=value

    return results


if __name__ == "__main__":

    # Read arguments
    parser = argparse.ArgumentParser(description="Plot metrics from results files")
    parser.add_argument("-o","--output-file", default="scaling", help="Output file")
    args=parser.parse_args()


    # Load the results, do once and store in dict in case of overlap
    allinputs=[]
    for frame in frames:
        for group in frame["inputs"]:
            for in_file in frame["inputs"][group]:
                if not os.path.isfile(in_file):
                    continue
                if not in_file in allinputs:
                    allinputs.append(in_file)
    results={}
    for filename in allinputs:
        results[filename]=import_results(filename)


    #Make all the frames
    for frame in frames:
        for ii,y in enumerate(frame["y"]):

            # Extract metrics
            x_metric=frame["x"]
            y_metric=frame["y"][ii]

            xs={group: [] for group in frame["inputs"]}
            ys={group: [] for group in frame["inputs"]}
            for ii,group in enumerate(frame["inputs"]):
                for in_file in frame["inputs"][group]:
                    if not in_file in results: continue
                    if x_metric in results[in_file]:
                        xs[group].append(results[in_file][x_metric])
                        ys[group].append(float(results[in_file][y_metric]))

            #If term goes negative
            if "loss" in y_metric:
                for group in ys:
                    if len(ys[group])==0: continue
                    ys[group]=np.asarray(ys[group])
                    delta_term=np.min(ys[group])
                    if delta_term<0: 
                        ys[group]=ys[group]-delta_term+1
            
            # Make plot
            fig, ax = plt.subplots(1,1)
            print(xs)
            print(ys)
            for group in xs:
                #ax.scatter(xs[group],ys[group],label=group)
                ax.plot(xs[group],ys[group],marker="o",label=group)

            #Style
            ax.set_xlabel(x_metric)
            ax.set_ylabel(y_metric)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.legend()
            fig.tight_layout()

            #Save output
            outdir="./Plots/"
            os.makedirs(outdir, exist_ok=True)
            name = args.output_file+"_"+frame["name"]+"_"+y
            fig.savefig(os.path.join(outdir,name+".png"))
            fig.savefig(os.path.join(outdir,name+".pdf"))

