import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.datasets import make_blobs

st.set_page_config(page_title='SVM Maximum-Margin Visualizer', layout='wide')
st.title('SVM: Maximum-Margin Hyperplane Visualizer')
st.caption('Topic 15 | Tanay Pandey | SAP ID: 590026923')

with st.sidebar:
    st.header('Controls')
    C = st.slider('Regularization parameter C', 0.1, 10.0, 1.0, 0.1)
    seed = st.slider('Dataset seed', 1, 20, 7)
    step = st.radio('Visualization step', [
        '1. Show data',
        '2. Decision boundary',
        '3. Margin boundaries',
        '4. Support vectors',
        '5. Final result'
    ])
    st.info('Try changing C. A smaller C allows more violations; a larger C penalizes them more strongly.')

X, y0 = make_blobs(n_samples=36, centers=[(-1.8,-1.4),(1.7,1.5)], cluster_std=0.85, random_state=seed)
y = np.where(y0 == 0, -1, 1)
clf = SVC(kernel='linear', C=C)
clf.fit(X, y)
w = clf.coef_[0]
b = clf.intercept_[0]
margin_width = 2.0 / np.linalg.norm(w)

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(X[y==-1,0], X[y==-1,1], marker='o', label='Class -1')
ax.scatter(X[y==1,0], X[y==1,1], marker='^', label='Class +1')
ax.set_xlabel('Feature 1')
ax.set_ylabel('Feature 2')
ax.set_title(step)
ax.grid(alpha=0.2)

xx = np.linspace(X[:,0].min()-1, X[:,0].max()+1, 250)
if abs(w[1]) > 1e-9:
    boundary = -(w[0]*xx + b)/w[1]
    plus = -(w[0]*xx + b - 1)/w[1]
    minus = -(w[0]*xx + b + 1)/w[1]
    if step != '1. Show data':
        ax.plot(xx, boundary, '-', linewidth=2, label='w^T x + b = 0')
    if step in ['3. Margin boundaries','4. Support vectors','5. Final result']:
        ax.plot(xx, plus, '--', linewidth=1.5, label='w^T x + b = +1')
        ax.plot(xx, minus, '--', linewidth=1.5, label='w^T x + b = -1')
if step in ['4. Support vectors','5. Final result']:
    sv = clf.support_vectors_
    ax.scatter(sv[:,0], sv[:,1], s=190, facecolors='none', edgecolors='black', linewidths=1.8, label='Support vectors')

ax.legend(loc='best')
st.pyplot(fig, use_container_width=True)

c1,c2,c3 = st.columns(3)
c1.metric('Support vectors', len(clf.support_vectors_))
c2.metric('Geometric margin', f'{margin_width:.3f}')
c3.metric('C', f'{C:.1f}')

if step == '1. Show data':
    st.write('We begin with two labelled classes. The aim is to find a separating line with the largest useful gap between them.')
elif step == '2. Decision boundary':
    st.latex(r'w^T x + b = 0')
    st.write('This is the learned separating hyperplane.')
elif step == '3. Margin boundaries':
    st.latex(r'w^T x + b = +1 \quad \text{and} \quad w^T x + b = -1')
    st.write('The distance between these two parallel boundaries is the margin.')
elif step == '4. Support vectors':
    st.write('Circled points are support vectors. They are the training points that directly determine the position of the boundary.')
else:
    st.latex(r'\text{Margin width} = \frac{2}{\|w\|}')
    st.write('The final view combines the decision boundary, margins and support vectors. Change C to observe how the fitted solution changes.')

st.divider()
st.subheader('Model values')
st.code(f'w = [{w[0]:.4f}, {w[1]:.4f}]\nb = {b:.4f}\nmargin = {margin_width:.4f}', language='text')
