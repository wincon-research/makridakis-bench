import os,numpy as np

def learned_forecast(y,cats,cal,prices,root):
 import lightgbm as lgb,torch
 from features2 import Features2
 from neural import Net,NeuralData
 from neural5 import Net5,NeuralData5
 cut=y.shape[1];h=28
 rec=Features2(np.pad(y,((0,0),(0,h))),cats,cal,prices,recursive=True).predict(lgb.Booster(model_file=os.path.join(root,'recursive_final.txt')),cut)
 device='cuda' if torch.cuda.is_available() else 'cpu';torch.set_num_threads(2)
 net=Net(cats).to(device);net.load_state_dict(torch.load(os.path.join(root,'hier_final_avg.pt'),map_location=device,weights_only=True));nd=NeuralData(y,cats,cal,prices,device=device);base=nd.predict(net,cut)
 del net,nd
 net5=Net5(cats).to(device);net5.load_state_dict(torch.load(os.path.join(root,'hier5_final_avg.pt'),map_location=device,weights_only=True));nd5=NeuralData5(y,cats,cal,prices,device=device);event=nd5.predict(net5,cut)
 pred=.3*rec+.1*base+.6*event
 gp,ix,A=group_prediction(y,cats,cal,root)
 ratio=np.clip(gp/(A@pred+1e-8),.5,2)
 return pred*ratio[ix]**.25

def group_prediction(y,cats,cal,root):
 import lightgbm as lgb
 from aggregate import grouping
 from features import Features
 ix,A=grouping(cats);gy=(A@y).astype('float32');gk=np.array([cats[np.where(ix==i)[0][0]] for i in range(len(gy))]);gk[:,0]=np.arange(len(gy))
 F=Features(gy,gk,cal,np.ones((len(gy),len(cal)),dtype='float32'));cut=y.shape[1]
 s=np.tile(np.arange(len(gy)),28);t=np.repeat(np.arange(cut,cut+28),len(gy));b=np.full(len(s),cut);x=F.make(s,t,b);scale=(F.cs[s,b]-F.cs[s,b-28])/28;x[:,15:44]/=scale[:,None]+1
 model=lgb.Booster(model_file=os.path.join(root,'group_final.txt'));gp=np.maximum(model.predict(x,num_threads=4)*(scale+1),0).reshape(28,len(gy)).T
 return gp,ix,A
