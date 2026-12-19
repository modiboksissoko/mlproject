from flask import Flask, request, render_template

from src.pipeline.predict_pipeline import CustomData, PredictPipeline

application = Flask(__name__)

app = application


@app.route("/")
def index():
    return render_template("home.html")


@app.route("/predictions", methods=['GET', 'POST'])
def predictiondata():
    if request.method == "GET":
        return render_template("predict.html")
    
    data = CustomData(
        gender=request.form.get('gender'),
        race_ethnicity=request.form.get('race_ethnicity'),
        parental_level_of_education=request.form.get('parental_level_of_education'),
        lunch=request.form.get('lunch'),
        test_preparation_course=request.form.get('test_preparation_course'),
        reading_score=request.form.get('reading_score'),
        writing_score=request.form.get('writing_score')
    )
    data_df = data.get_data_as_data_frame()
    predict_pipeline = PredictPipeline()
    result = predict_pipeline.get_prediction(data_df)

    return render_template("predict.html", results=result[0])


if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True)