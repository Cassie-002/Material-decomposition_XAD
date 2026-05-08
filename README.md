OM DIT TE RUNNEN, DOE:

conda create -n xad_env python=3.11 -y
conda activate xad_env
pip install numpy==2.2.4 scipy pydicom==3.0.1 matplotlib==3.9.3 PyQt5

Wat er nog niet werkt:
1. Sagitaal en coronaal views zijn niet op juiste aspect ratio, dus ik zou alleen Axiaal gebruiken
2. Metadata viewer werkt niet
3. 

TODO's:
1. Toevoegen meer materialen
2. Fix de Coronal en Sagitaal views


