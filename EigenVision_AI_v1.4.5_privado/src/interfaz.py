"""EigenVision 1.4.5: interfaz de laboratorio. Conserva el modelo PCA/KNN original."""
from pathlib import Path
import sys
import time
import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
from .calidad import auditar_datos
from .imagenes import crear_detector_rostros, recortar_rostro, preparar_rostro_desde_gris, cargar_dataset
from .modelo import ReconocedorEigenfaces
from .experimento import comparar_componentes

BG='#eef2f6'; WHITE='#ffffff'; INK='#142c43'; MUTED='#526579'; NAV='#142c43'; ACC='#087e8b'; LINE='#dce4eb'; GREEN='#14765d'; RED='#a33b40'
FONT='Segoe UI'

def resumen(metricas):
    if not metricas: return 0,0,'—'
    n=metricas['numero_muestras_independientes']; a=round(n*metricas['exactitud'])
    return n,a,f"{metricas['exactitud']*100:.1f}%"

class Laboratorio:
    def __init__(self, graficas, resultados, metricas, modelo, args):
        self.graficas=graficas; self.resultados=resultados; self.metricas=metricas; self.modelo=modelo; self.args=args
        self.raiz=Path(args.datos).resolve(); self.root=tk.Tk(); self.root.title('EigenVision • Estudio de componentes principales | 1.4.5'); self.root.geometry('1180x740'); self.root.minsize(950,650); self.root.configure(bg=BG)
        self.cap=None; self.after=None; self.foto=None; self.ultima=0; self.pred=None; self.images=[]; self.modo=tk.StringVar(value='deteccion'); self.page=''; self.comparacion=None
        self.root.protocol('WM_DELETE_WINDOW', self.cerrar); self.root.bind('<F11>',lambda e:self.root.attributes('-fullscreen',not bool(self.root.attributes('-fullscreen')))); self.root.bind('<Escape>',lambda e:self.root.attributes('-fullscreen',False))
        style=ttk.Style(self.root); style.theme_use('clam'); style.configure('Treeview',font=(FONT,10),rowheight=29,background=WHITE,fieldbackground=WHITE,foreground=INK,borderwidth=0); style.configure('Treeview.Heading',font=(FONT,10,'bold'),background='#e2eaf0',foreground=INK); style.map('Treeview',background=[('selected','#d2ecee')],foreground=[('selected',INK)])
        self.side=tk.Frame(self.root,bg=NAV,width=232); self.side.pack(side='left',fill='y'); self.side.pack_propagate(False)
        self.label(self.side,'EV  /  1.4.5',19,'bold',bg=NAV,fg='#87d8d8').pack(anchor='w',padx=21,pady=(26,2)); self.label(self.side,'EIGENVISION\nESTUDIO PCA',15,'bold',bg=NAV,fg=WHITE).pack(anchor='w',padx=21,pady=(0,26))
        self.nav={}
        for key,name in [('inicio','01  Resumen'),('camara','02  Cámara local'),('evaluacion','03  Evaluación'),('matrices','04  Laboratorio PCA'),('auditoria','05  Auditoría')]:
            b=tk.Button(self.side,text=name,command=lambda k=key:self.go(k),font=(FONT,11),anchor='w',bg=NAV,fg=WHITE,activebackground=ACC,activeforeground=WHITE,bd=0,padx=20,pady=15,cursor='hand2'); b.pack(fill='x',padx=10,pady=3); self.nav[key]=b
        self.label(self.side,'Uso académico\nProcesamiento local\nNo verifica identidades',10,bg=NAV,fg='#b8cbd9',justify='left').pack(side='bottom',anchor='w',padx=21,pady=21)
        self.main=tk.Frame(self.root,bg=BG); self.main.pack(side='left',fill='both',expand=True)
        top=tk.Frame(self.main,bg=WHITE,padx=22,pady=10); top.pack(fill='x'); self.label(top,'ÁLGEBRA MATRICIAL  /  VISIÓN ARTIFICIAL',10,'bold',bg=WHITE,fg=ACC).pack(side='left'); self.button(top,'Pantalla completa',lambda:self.root.attributes('-fullscreen',not bool(self.root.attributes('-fullscreen'))),secondary=True).pack(side='right')
        self.label(self.main,'PCA + KNN • Adaptación educativa del proyecto original de Dokjakim51 • Datos privados',9,fg=MUTED).pack(side='bottom',anchor='w',padx=24,pady=(0,8))
        self.body=tk.Frame(self.main,bg=BG,padx=24,pady=16); self.body.pack(fill='both',expand=True); self.go('inicio')
    def label(self,p,text,size=11,weight='normal',bg=BG,fg=INK,**kw): return tk.Label(p,text=text,font=(FONT,size,weight),bg=bg,fg=fg,**kw)
    def button(self,p,text,command,secondary=False): return tk.Button(p,text=text,command=command,font=(FONT,10,'bold'),bg='#e5edf2' if secondary else ACC,fg=INK if secondary else WHITE,activebackground='#c2e5e6',activeforeground=INK,bd=0,padx=14,pady=9,cursor='hand2')
    def card(self,p): return tk.Frame(p,bg=WHITE,highlightbackground=LINE,highlightthickness=1,padx=15,pady=12)
    def heading(self,title,desc):
        self.label(self.body,title,24,'bold').pack(anchor='w'); self.label(self.body,desc,10,fg=MUTED,wraplength=800,justify='left').pack(anchor='w',pady=(4,14))
    def go(self,key):
        self.stop(); self.page=key; self.images=[]
        for child in self.body.winfo_children(): child.destroy()
        for k,b in self.nav.items(): b.configure(bg=ACC if k==key else NAV)
        getattr(self,'show_'+key)()
    def run(self): self.root.mainloop()
    def cerrar(self): self.stop(); self.root.destroy()
    def kpis(self,p,items):
        row=tk.Frame(p,bg=BG); row.pack(fill='x',pady=(0,12));
        for title,value,sub in items:
            f=self.card(row); f.pack(side='left',fill='both',expand=True,padx=(0,8)); self.label(f,title,10,'bold',bg=WHITE,fg=MUTED).pack(anchor='w'); self.label(f,value,23,'bold',bg=WHITE,fg=ACC).pack(anchor='w',pady=5); self.label(f,sub,9,bg=WHITE,fg=MUTED,wraplength=180,justify='left').pack(anchor='w')
    def show_inicio(self):
        self.heading('Panel de investigación','Estudia la representación matricial, la reducción de dimensiones y la clasificación experimental.')
        n,a,ex=resumen(self.metricas); m=self.modelo
        self.kpis(self.body,[('Muestras de entrenamiento',str(len(m.X)) if m else '—','Datos locales'),('Evaluación',f'{a}/{n}' if n else '—', 'Aciertos en las pruebas'),('Varianza conservada',f'{m.pca.explained_variance_ratio_.sum()*100:.2f}%' if m else '—','Componentes PCA')])
        f=self.card(self.body); f.pack(fill='x',pady=(0,12)); self.label(f,'Flujo del experimento',14,'bold',bg=WHITE).pack(anchor='w')
        row=tk.Frame(f,bg=WHITE); row.pack(fill='x',pady=12)
        for idx,(a,b) in enumerate([('01','Imagen'),('02','Matriz X'),('03','Centrado'),('04','PCA'),('05','KNN')]):
            box=tk.Frame(row,bg='#e9f5f5',padx=10,pady=13); box.pack(side='left',expand=True,fill='x',padx=3); self.label(box,a,10,'bold',bg='#e9f5f5',fg=ACC).pack(); self.label(box,b,11,'bold',bg='#e9f5f5').pack()
        f=self.card(self.body); f.pack(fill='both',expand=True); self.label(f,'Guía de demostración',14,'bold',bg=WHITE).pack(anchor='w')
        for t in ['Evaluación: revisa las predicciones y la matriz de confusión.','Laboratorio PCA: inspecciona dimensiones, eigenfaces y comparación de componentes.','Cámara local: prueba detección o coincidencias tentativas.','Auditoría: verifica la separación de entrenamiento y prueba.']:
            self.label(f,'•  '+t,11,bg=WHITE,wraplength=800,justify='left').pack(anchor='w',pady=6)
        self.label(f,'Los resultados de un conjunto pequeño no garantizan exactitud general. Sin umbral validado no se verifica identidad.',10,bg=WHITE,fg=MUTED,wraplength=800,justify='left').pack(anchor='w',pady=8)
    def table(self,p,columns,rows,height=6):
        frame=tk.Frame(p,bg=WHITE); frame.pack(fill='both',expand=True); tree=ttk.Treeview(frame,columns=[str(i) for i in range(len(columns))],show='headings',height=height); sb=ttk.Scrollbar(frame,orient='vertical',command=tree.yview); tree.configure(yscrollcommand=sb.set); sb.pack(side='right',fill='y'); tree.pack(side='left',fill='both',expand=True)
        for i,(name,width) in enumerate(columns): tree.heading(str(i),text=name); tree.column(str(i),width=width,minwidth=65,anchor='center')
        for i,r in enumerate(rows): tree.insert('', 'end',iid=str(i),values=r)
        return tree
    def show_evaluacion(self):
        self.heading('Evaluación independiente','Resultados de las imágenes de prueba; el apoyo KNN no es una probabilidad de identidad.')
        n,a,ex=resumen(self.metricas); self.kpis(self.body,[('Pruebas',str(n),'Imágenes evaluadas'),('Aciertos',str(a),'Coincidencias de etiquetas'),('Exactitud',ex,'Solo este conjunto')]); lower=tk.Frame(self.body,bg=BG); lower.pack(fill='both',expand=True)
        f=self.card(lower); f.pack(side='left',fill='both',expand=True,padx=(0,9)); self.label(f,'Registro de pruebas',14,'bold',bg=WHITE).pack(anchor='w',pady=(0,8)); rows=[(r['archivo'],r['etiqueta_esperada'],r['prediccion'],'Sí' if r['prediccion']==r['etiqueta_esperada'] else 'No') for r in self.resultados]; tree=self.table(f,[('Archivo',110),('Esperada',85),('Predicción',85),('Acierto',62)],rows,8)
        detail=self.card(lower); detail.pack(side='right',fill='both'); self.label(detail,'Detalle / confusión',13,'bold',bg=WHITE).pack(anchor='w'); preview=self.label(detail,'Selecciona una prueba',10,bg=WHITE,fg=MUTED); preview.pack(pady=10); info=self.label(detail,'',10,bg=WHITE,wraplength=200,justify='left'); info.pack(anchor='w');
        def select(e=None):
            ids=tree.selection()
            if not ids:return
            i=int(ids[0]); r=self.resultados[i]; info.config(text=f"Distancia PCA: {r['distancia_pca']:.3f}\nApoyo KNN: {r['apoyo_vecinos_no_probabilidad']:.2f}")
            if i<len(self.graficas):
                mat=self.graficas[i][0]; pic=ImageTk.PhotoImage(Image.fromarray((np.clip(mat,0,1)*255).astype('uint8')).resize((120,120))); preview.image=pic; preview.config(image=pic,text='')
        tree.bind('<<TreeviewSelect>>',select)
        if rows: tree.selection_set('0'); select()
        if self.metricas:
            labels=self.metricas['etiquetas']; mat=self.metricas['matriz_confusion']; self.label(detail,'Matriz de confusión\nFilas: real / columnas: predicha',10,'bold',bg=WHITE,justify='left').pack(anchor='w',pady=(12,4)); self.label(detail,'     '+' '.join(labels)+'\n'+'\n'.join(f'{l}:  '+ '    '.join(map(str,row)) for l,row in zip(labels,mat)),9,bg=WHITE,justify='left',wraplength=220).pack(anchor='w')
    def show_matrices(self):
        self.heading('Laboratorio de componentes','Observa las operaciones de álgebra matricial y el efecto de la dimensionalidad.')
        if not self.modelo: self.label(self.body,'Añade datos válidos y reinicia para entrenar.').pack(anchor='w'); return
        m=self.modelo; k=m.pca.n_components_; d=m.X.shape[1]; self.kpis(self.body,[('Dimensión original',str(d),'Valores por imagen'),('Componentes',str(k),'Variables proyectadas'),('Reducción',f'{100*(1-k/d):.4f}%','No equivale a varianza')]); tabs=ttk.Notebook(self.body); tabs.pack(fill='both',expand=True); f=self.card(tabs); g=self.card(tabs); h=self.card(tabs); tabs.add(f,text='Matrices y fórmulas'); tabs.add(g,text='Eigenfaces'); tabs.add(h,text='Comparación PCA')
        text=tk.Text(f,font=('Consolas',10),wrap='word',bg=WHITE,fg=INK,bd=0); bar=ttk.Scrollbar(f,command=text.yview); text.configure(yscrollcommand=bar.set); bar.pack(side='right',fill='y'); text.pack(fill='both',expand=True); text.insert('1.0',m.resumen_matematico()+'\nX_c = X - media\nG = X_c @ X_c.T / (n - 1)\nY = X_c @ W\nReducción dimensional ≠ varianza conservada.'); text.configure(state='disabled')
        gallery=tk.Frame(g,bg=WHITE); gallery.pack(fill='both',expand=True); items=[('Rostro promedio',m.rostro_promedio)]+[(f'Componente {i+1}',v) for i,v in enumerate(m.eigenfaces[:8])]
        for i,(name,arr) in enumerate(items):
            box=tk.Frame(gallery,bg=WHITE); box.grid(row=i//5,column=i%5,padx=4,pady=5,sticky='nsew'); gallery.columnconfigure(i%5,weight=1); lo,hi=arr.min(),arr.max(); a=(arr-lo)/max(hi-lo,1e-12); pic=ImageTk.PhotoImage(Image.fromarray((a*255).astype('uint8')).resize((90,90))); self.images.append(pic); tk.Label(box,image=pic,bg=WHITE).pack(); self.label(box,name,9,bg=WHITE).pack()
        self.label(h,'Comparación de reconstrucción sobre el mismo entrenamiento',12,'bold',bg=WHITE).pack(anchor='w'); self.label(h,'Varianza y error MSE; no mide exactitud de clasificación.',10,bg=WHITE,fg=MUTED).pack(anchor='w',pady=(3,8));
        if self.comparacion is None: self.comparacion=comparar_componentes(m.X,[2,5,10,12])
        rows=[(r['solicitados'],r['componentes'],f"{r['varianza_pct']:.2f}%",f"{r['reduccion_pct']:.4f}%",f"{r['error_reconstruccion_mse']:.7f}") for r in self.comparacion]; self.table(h,[('Solicitados',85),('Efectivos',85),('Varianza',105),('Reducción',105),('MSE',115)],rows,4)
    def show_auditoria(self):
        self.heading('Control de datos','Comprueba archivos duplicados y separación entre entrenamiento y prueba.'); f=self.card(self.body); f.pack(fill='both',expand=True); t=tk.Text(f,font=('Consolas',11),bg=WHITE,fg=INK,wrap='word',bd=0); t.pack(fill='both',expand=True)
        def refresh():
            a=auditar_datos(self.raiz/'personas',self.raiz/'prueba'); t.config(state='normal'); t.delete('1.0','end'); t.insert('1.0',('AUDITORÍA CORRECTA\n' if a.valido else 'REVISAR DATOS\n')+a.mostrar()); t.config(state='disabled')
        self.button(f,'Actualizar auditoría',refresh).pack(anchor='e',pady=6); refresh()
    def show_camara(self):
        self.heading('Cámara local','La cámara inicia solo al pulsar el botón. No se guardan fotogramas.')
        bar=tk.Frame(self.body,bg=BG); bar.pack(fill='x',pady=(0,8));
        for text,mode in [('Solo detección','deteccion'),('Coincidencia experimental','reconocimiento')]: tk.Radiobutton(bar,text=text,variable=self.modo,value=mode,command=self.stop,bg=BG,fg=INK,activebackground=BG,font=(FONT,10)).pack(side='left',padx=4)
        self.start_btn=self.button(bar,'Iniciar cámara',self.toggle); self.start_btn.pack(side='right'); self.status=self.label(self.body,'Cámara apagada',11,fg=MUTED,wraplength=760,justify='left'); self.status.pack(side='bottom',anchor='w',pady=8); self.view=tk.Label(self.body,text='Vista previa local',bg='#122335',fg=WHITE,font=(FONT,16)); self.view.pack(fill='both',expand=True)
    def stop(self):
        if self.after is not None: self.root.after_cancel(self.after); self.after=None
        if self.cap is not None: self.cap.release(); self.cap=None
        self.pred=None; self.foto=None; self.ultima=0
        if self.page=='camara' and hasattr(self,'view') and self.view.winfo_exists(): self.view.config(image='',text='Cámara apagada'); self.status.config(text='Cámara apagada'); self.start_btn.config(text='Iniciar cámara')
    def toggle(self):
        if self.cap is not None: self.stop(); return
        try:
            if self.modo.get()=='reconocimiento' and self.modelo is None:
                a=auditar_datos(self.raiz/'personas',self.raiz/'prueba');
                if not a.valido: raise ValueError(a.mostrar())
                X,y,_=cargar_dataset(self.raiz/'personas',tuple(self.args.tamano)); self.modelo=ReconocedorEigenfaces(tuple(self.args.tamano),self.args.componentes,self.args.vecinos); self.modelo.entrenar(X,y)
            self.detector=crear_detector_rostros(); indices=[self.args.camara,1] if self.args.camara!=1 else [1,0]; backends=[cv2.CAP_DSHOW,cv2.CAP_ANY] if sys.platform.startswith('win') else [cv2.CAP_ANY]
            for i in indices:
                for b in backends:
                    cap=cv2.VideoCapture(i,b)
                    if cap.isOpened() and cap.read()[0]: self.cap=cap; break
                    cap.release()
                if self.cap is not None: break
            if self.cap is None: raise RuntimeError('No hay cámara disponible. Comprueba permisos y cierra otras aplicaciones.')
            self.start_btn.config(text='Detener cámara'); self.tick()
        except Exception as e: self.stop(); messagebox.showerror('Cámara',str(e),parent=self.root)
    def tick(self):
        self.after=None
        if self.cap is None:return
        try:
            ok,frame=self.cap.read()
            if not ok: raise RuntimeError('No se pudo leer la cámara.')
            frame=cv2.flip(frame,1); gris=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY); rostros=self.detector.detectMultiScale(gris,scaleFactor=1.1,minNeighbors=5,minSize=(45,45)); modo=self.modo.get(); text=f'Rostros detectados: {len(rostros)}'
            for x,y,w,h in rostros: cv2.rectangle(frame,(x,y),(x+w,y+h),(110,210,120),2)
            if modo=='reconocimiento':
                if len(rostros)==1:
                    if self.pred is None or time.monotonic()-self.ultima>=0.35:
                        _,v=preparar_rostro_desde_gris(recortar_rostro(gris,rostros[0]),self.modelo.tamano_imagen); self.pred=self.modelo.predecir(v,umbral=self.args.umbral); self.ultima=time.monotonic()
                    text=f'Coincidencia tentativa: {self.pred.etiqueta}. No verifica identidad.'
                else: self.pred=None; text='Se requiere un único rostro visible para la coincidencia experimental.'
            self.status.config(text=text); img=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)); img.thumbnail((max(280,self.view.winfo_width()-10),max(180,self.view.winfo_height()-10))); self.foto=ImageTk.PhotoImage(img); self.view.config(image=self.foto,text=''); self.after=self.root.after(45,self.tick)
        except Exception as e: self.stop(); self.status.config(text=str(e))
