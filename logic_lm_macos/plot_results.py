import argparse,csv
from pathlib import Path
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--run',default='runs/continue20');a=p.parse_args();root=Path(a.run)
with open(root/'history.csv',newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
x=[int(r['epoch']) for r in rows]
for k,label in [('grammar','Grammar'),('logical_equivalence','First equality'),('full_conversation','Full conversation'),('ordinary_binary','Binary interpretation')]:plt.plot(x,[100*float(r[k]) for r in rows],marker='o',label=label)
plt.axhline(50,linestyle='--',linewidth=1,label='50% reference');plt.xlabel('Additional complete epochs');plt.ylabel('Accuracy (%)');plt.ylim(0,100);plt.legend();plt.grid(alpha=.2);plt.tight_layout();plt.savefig(root/'accuracy.png',dpi=160);plt.close()
for k,label in [('hidden_Y_generated_answer_rate','Y context'),('hidden_Z_generated_answer_rate','Z context')]:plt.plot(x,[100*float(r[k]) for r in rows],marker='o',label=label)
plt.xlabel('Additional complete epochs');plt.ylabel('Generated hidden answer (%)');plt.ylim(0,100);plt.legend();plt.grid(alpha=.2);plt.tight_layout();plt.savefig(root/'hidden_context.png',dpi=160);plt.close()
print('Saved plots in',root)
