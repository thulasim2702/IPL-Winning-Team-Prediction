    input_data = pd.DataFrame([{
        "season": season,
        "team1": team1,
        "team2": team2,
        "toss_winner": toss_winner,
        "toss_decision": toss_decision,
        "venue": venue
    }])

    input_data = input_data.astype(str)

    probabilities = model.predict_proba(input_data)[0]
    classes = list(model.classes_)

    team1_prob = probabilities[classes.index(1)] * 100
    team2_prob = probabilities[classes.index(0)] * 100
