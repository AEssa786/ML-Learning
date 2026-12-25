"""
Lesson 01 - Machine Learning Fundamentals¶
Objective
Develop a conventional customer risk prediction engine that will serve as our baseline for future ML models.

Prediction target
Determine whether an invoice will remain unpaid 30 days after its due date.
"""

#Defining Data set
#Rows are Samples
#Individual data (columns) wihtin each sample is a Feature
# Columns represent average payment delay, credit
# utilisation and historical late payment rate.
x=[
    [3, 0.25, 0.05],
    [22, 0.90, 0.60],
    [7, 0.50, 0.15],
    [30, 0.95, 0.80],
    [5, 0.40, 0.10],
    [18, 0.80, 0.45],
    [12, 0.65, 0.30],
    [25, 0.85, 0.70],
    [2, 0.90, 0.05],
    [14, 0.55, 0.25]
]

#Known Outputs, called Labels
y= [0, 1, 0, 1, 0, 1, 1, 1, 0, 0]

print(f"Samples: {len(x)}")
print(f"Features: {len(x[0])}")
print(f"Labels: {len(y)}")

"""
Conventional Risk Scoring Algorithm
Features:
- Average historical payment delay
- Credit utilisation
- Historical late payment rate

The algorithm uses manually defined weights and a classification threshold of 0.5.
"""

def calculateRisk(avgDelay, creditUtil, lateRate):
    delay = min(avgDelay/30, 1)
    #Hardcoded Weights being used
    score = (
        delay * 0.40 +
        creditUtil * 0.35 +
        lateRate * 0.25
    )

    return score

def predict(avgDelay, creditUtil, lateRate):
    score = calculateRisk(avgDelay, creditUtil, lateRate)
    return int(score >= 0.5)

print(f"\nCalulculated risks score with hardcoded weights: {calculateRisk(*x[0])}")
print(f"Is this a risky score: {predict(*x[0])}, cause it's lower than 0.5")

"""
Model Evaluation
Evaluate the baseline algorithm against the known historical outcomes and calculate its accuracy.
"""

correctPredictions = 0
for i in range(len(x)):
    prediction = predict(*x[i])
    if(prediction == y[i]):
        correctPredictions += 1
        print(f"prediction for sample {i}: \nPredicted: {prediction} \nActual: {y[i]} \nVerdict: Correct!\n---------------------------------------------------")
    else:
        print(f"prediction for sample {i}: \nPredicted: {prediction} \nActual: {y[i]} \nVerdict: Incorrect!\nxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx")

print(f"Overall Accuracy: {(correctPredictions/len(x)) * 100}%")


"""
Learning Optimal Weights
"""
# Function to still calculate risk, but with weights as a parameter
def calculateRiskWithWeights(
    avgDelay,
    creditUtil,
    lateRate,
    weights
):
    delay = min(avgDelay / 30, 1)

    score = (
        delay * weights[0] +
        creditUtil * weights[1] +
        lateRate * weights[2]
    )

    return score

#Function to evaulate how accurate those weights are, evaluating the acutal answers gotten
# by the algorithm against our expected outcomes (Labels)
def evaluateWeights(weights, x, y):
    correctPredictions = 0
    for i in range(len(x)):
        prediction = (calculateRiskWithWeights(*x[i], weights)) >= 0.5
        if(prediction == y[i]):
            correctPredictions += 1
    return (correctPredictions/len(x))

print(f"\nEvaluated accuracy of hardcoded weights: {evaluateWeights([0.40, 0.35, 0.25], x, y)}")

#"Machine Learning", brute force learning the most optimal weights for accuracy
def learnWeights(x, y):
    rw = [0.00, 0.00, 0.00]
    highestAccuracy = -1

    for w1 in range(21):
        for w2 in range(21 - w1):
            w3 = 20 - w1 - w2

            w = [w1 / 20, w2 / 20, w3 / 20]

            # Evaluate the current weights
             # Check if accuracy improved
            # If it improved, update rw
            # and highestAccuracy
            if (evaluateWeights(w, x, y) > highestAccuracy):
                highestAccuracy = (evaluateWeights(w, x, y))
                rw = w

    return rw, highestAccuracy

#Pass in the dataset so it can brute force the best weights for it
print(f"Most optimal weights: {learnWeights(x, y)}")

"""
Evaluating Generalisation¶
Compare the baseline and learned models using previously unseen customer data.
"""

#New, unseen data
x_test = [
    [4, 0.35, 0.10],
    [16, 0.72, 0.35],
    [10, 0.76, 0.20],
    [23, 0.30, 0.40],
    [5, 0.88, 0.12],
    [35, 0.55, 0.65],
    [11, 0.58, 0.22],
    [18, 0.46, 0.55]
]

y_test = [0, 1, 1, 1, 0, 1, 0, 1]

MlWeights = learnWeights(x, y)[0]
hardWeights = [0.40, 0.35, 0.25]

print(f"\nHardcoded Weight accuracy on new data: {evaluateWeights(hardWeights, x_test, y_test)} \n\tMisclassified Samles:")

for i in range(len(x_test)):
    prediction = predict(*x_test[i])
    if(prediction != y_test[i]):
        print(f"\t\tprediction for sample {i} Incorrect: \n\t\tPredicted: {prediction} "
              f"\n\t\tActual: {y_test[i]} \n\t\tVerdict: Incorrect!"
              f"\nxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx")

print(f"Learned Weight accuracy on new data: {evaluateWeights(MlWeights, x_test, y_test)}")
for i in range(len(x_test)):
    prediction = int(
        calculateRiskWithWeights(*x_test[i], MlWeights) >= 0.5
    )
    if(prediction != y_test[i]):
        print(f"\t\tprediction for sample {i} Incorrect: \n\t\tPredicted: {prediction} "
              f"\n\t\tActual: {y_test[i]} \n\t\tVerdict: Incorrect!"
              f"\nxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx")


"""
The learned weights didn't work well for this unseen data set. Our goal is to make
it accurate for unseen data, this is called generalisation
"""