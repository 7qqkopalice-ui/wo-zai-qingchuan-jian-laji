def iou(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]))
    h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h
    return w*h/union if union>0 else 0.

def small(box,w,h):
    x,y,r,b=box
    return (r-x)*(b-y)*(640/max(w,h))**2 < 32**2

