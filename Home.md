정책의 흐름에 관심이 있어서 시간별로 나타난 정책에 대하여 간단한 EDA를 진행하였습니다. 

또한 정책의 자연어에 대한 NLP를 진행해보았습니다. 

---

# 국도교통빅데이터 정책 분석

![](https://user-images.githubusercontent.com/38639197/105650175-41923a00-5ef6-11eb-8b2e-6730614512cf.png)

### 목표

정책 데이터에 대한 EDA를 진행하여 정책의 흐름을 살펴보고 유의미한 결론을 내린다.

### 정책

종류

* Alert
  * 안전을 위해서 Alert Level에 따라서 인구 이동량 상승에 제한을 둘 필요가 있어 보인다.
* Immigration
  * 특정 나라에 대한 이동 제한은 국내의 이동량과의 관계 파악을 통해 이동량을 확인할 수 있다.
  * 해외여행의 경우, 국내 여행으로 대체될 수 있음. ex) 제주도
* Health
  * 마스크 관련 정책으로 마스크 유통량이 증가할 경우, 사용량이 증가할 수 있다. 이동량이 많을지라도 감염률이 낮아질 수 있음
* Social
  * 사회적 거리두기 캠페인은 시민의식을 높여 이동량을 낮추게 된다.
* Education
  * 학교의 오프라인 수업 여부에 따라서 감염량이 달라짐.
* Technology
  * 마스크 공급에 도움을 준다.
  * 마스크 착용을 높이는데 기여
* Administrative
  * 노래방, 유흥주점의 영업 금지는 코로나 유행에 영향을 미칠 수 있다.
* Transformation
  * Mask 미착용자의 버스 제한이 버스 이용에 영향을 미칠 수 있음

### 결론

시기별로 유행하는 정책의 종류가 다르다.

교통 데이터와 정책의 종류의 관계를 살펴볼 필요가 있다.

### 분석
1. 시간별 정책의 종류
2. 정책의 비율
3. 정책 자연어에 대한 NLP
4. 정책 데이터에 대한 감성 분석
    * 감정이랑 전혀 다른 방향으로 나타나기도 함
    * ex) Weak, Strong은 정책에서 각각 긍정과 부정이나 감정분석에서는 정반대로 작용

<pre>
<code>
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly
</code>
</pre>

<pre>
<code>
policy_df = pd.read_csv("/content/drive/My Drive/Data/COVID_19(수정)/Policy.csv")
</code>
</pre>

<pre>
<code>
def func(x):
    if x=='nan':
        return '0721'
    else:
        return x[5:7]+x[8:10]

policy_df['start_date'] = policy_df['start_date'].apply(lambda x: func(str(x)))
policy_df['end_date'] = policy_df['end_date'].apply(lambda x: func(str(x)))

_ = policy_df.sort_values(by='start_date')
</code>
</pre>
![](https://user-images.githubusercontent.com/38639197/105650285-ad74a280-5ef6-11eb-8eab-0b4220efa7f9.png)

* Education(보라색)은 특정 시기에 몰려있습니다.
* Immigration은 3월부터 4월까지 지속적으로 나타났습니다.
* 최근에는 Administravie, Transformation 에 대한 정책이 진행되었습니다.
* 9월달 개학과 관련되서 교육정책이 비슷한 분포로 나올지 궁금하네요.
* 제 예상으로는 사회적으로 이슈가 되는 것들 위주로 정책을 만드는 것 같습니다.

<pre>
<code>
import numpy as np

temp = policy_df.groupby(['type']).count()[['start_date']].reset_index()
temp.columns = ['type', 'count']
size = list(temp['count'])

source_labels = temp['type']
source_counts = temp['count']

# Make square figures and axes
plt.figure(1, figsize=(20,10))

cmap = plt.get_cmap('Spectral')
colors = [cmap(i) for i in np.linspace(0, 1, 8)]
source_pie = plt.pie(source_counts, labels=source_labels, autopct='%1.1f%%', shadow=True, colors=colors)


plt.show()
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105650339-dac15080-5ef6-11eb-8452-058dd1f60880.png)

* 교육, 건강, 이민과 관련된 정책이 가장 큰 비중을 차지합니다.
* 종류별로 정책의 비율이 비슷한 걸 확인할 수 있습니다.
* 이미 나와있는 정책에 관련된 정책이 추가적으로 나오는 것 같습니다. (예상)

### Policy Detail NLP

<pre>
<code>
from sklearn.feature_extraction.text import CountVectorizer
_ = sns.color_palette("hls", 8)

policy_df['gov_policy'].fillna("", inplace=True)
policy_df['detail'].fillna("", inplace=True)

def get_top_n_words(corpus, n=None):
    vec = CountVectorizer().fit(corpus)
    bag_of_words = vec.transform(corpus)
    sum_words = bag_of_words.sum(axis=0) 
    words_freq = [(word, sum_words[0, idx]) for word, idx in vec.vocabulary_.items()]
    words_freq =sorted(words_freq, key = lambda x: x[1], reverse=True)
    return words_freq[:n]

common_words = get_top_n_words(policy_df['gov_policy'], 20)

df1 = pd.DataFrame(common_words, columns = ['gov_policy' , 'count'])
df1 = df1.groupby('gov_policy').sum()['count'].sort_values(ascending=False).reset_index()
df1.columns = ['word', 'count']

common_words = get_top_n_words(policy_df['detail'], 20)

df2 = pd.DataFrame(common_words, columns = ['detail' , 'count'])
df2 = df2.groupby('detail').sum()['count'].sort_values(ascending=False).reset_index()
df2.columns = ['word', 'count']

df1.merge(df2)


plt.figure(figsize=(15,7))
ax = sns.barplot('word', y="count", data=df1,
                  saturation=.5)

_ = ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
ax.set_xlabel("Word (gov_policy + detail)")
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105650373-f298d480-5ef6-11eb-842e-c0f730b0b648.png)

* 교육과 관련된 단어가 제일 많이 쓰였고, 이민이 두번째로 많이 쓰였습니다.

### sentiment polarity score (Useless)

<pre>
<code>
from textblob import TextBlob

sns.set_palette("viridis")
policy_df['polarity'] = policy_df['detail'].map(lambda text: TextBlob(text).sentiment.polarity)
sns.distplot(policy_df['polarity'], kde=False, rug=True, bins=15)
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105650389-047a7780-5ef7-11eb-92be-c1a31e48ff3b.png)

* 단어의 대부분은 Polarity가 없는 걸 확인할 수 있습니다.
* 또한 Polarity가 있을지라도 감정단어의 의미와 COVID에서 사용되는 단어의 의미가 다릅니다. (Domain Specific 하지 않음)

<pre>
<code>
policy_df[policy_df['polarity']< -0.2]
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105650450-1f4cec00-5ef7-11eb-8e9c-ca1c7024125a.png)

<pre>
<code>
policy_df[policy_df['polarity']> 0.2]
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105650471-2a078100-5ef7-11eb-83bb-256bc1c2b03b.png)

<pre>
<code>
policy_df['word_count'] = policy_df['detail'].apply(lambda x: len(str(x).split()))
sns.distplot(policy_df['word_count'], kde=False, rug=True, bins=15)
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105650502-43a8c880-5ef7-11eb-8a5e-94b99ce887fb.png)

## Appendix

Type 별로 Policy 내용을 모아두었습니다.

관심있으신 정책 종류를 보시면 좋을 것 같습니다 :)

<pre>
<code>
policy_df[policy_df['type']=="Alert"]
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105650525-558a6b80-5ef7-11eb-87dd-8ad797b4e76f.png)

<pre>
<code>
policy_df[policy_df['type']=="Immigration"]
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105650544-633ff100-5ef7-11eb-9795-55e8b9fd03c6.png)

<pre>
<code>
policy_df[policy_df['type']=="Health"]
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105650569-705ce000-5ef7-11eb-93a6-f52caefb0aa7.png)

<pre>
<code>
policy_df[policy_df['type']=="Social"]
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105650798-4bb53800-5ef8-11eb-9db4-7a6d4a598e96.png)

<pre>
<code>
policy_df[policy_df['type']=="Education"]
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105650828-64255280-5ef8-11eb-97a7-e97fb32378ce.png)

<pre>
<code>
policy_df[policy_df['type']=="Technology"]
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105650866-815a2100-5ef8-11eb-905d-65d1d36d9ab3.png)

<pre>
<code>
policy_df[policy_df['type']=="Administrative"]
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105650908-a77fc100-5ef8-11eb-8c10-0b792f319492.png)

<pre>
<code>
policy_df[policy_df['type']=="Transformation"]
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105650920-b2d2ec80-5ef8-11eb-8e57-ce12761c2b5f.png)

EDA 진행해서 올리는 것은 처음인데 무엇보다 어떤 내용을 분석해야 하는지 고민이 많았습니다.

코로나가 빨리 종식되지 않을 것 같지만... 언능 끝났으면 좋겠습니다.

내용에 대해서 비평, 코멘트, 칭찬등은 모두 환영입니다.

Thank you for reading my article ! 🙋‍♂️🙋‍♂️ :)
