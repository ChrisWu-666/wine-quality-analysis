function predictWine(model, values) {
  const x = values.map(Math.fround), p = model.labels.map(()=>0);
  for (const [left,right,feature,threshold,prob] of model.forest) {
    let n=0; while(left[n]!==-1) n=x[feature[n]]<=threshold[n]?left[n]:right[n];
    prob[n].forEach((v,i)=>p[i]+=v/model.forest.length);
  }
  return {probabilities:p,label:model.labels[p.indexOf(Math.max(...p))]};
}
if(typeof module!=='undefined') module.exports=predictWine;
